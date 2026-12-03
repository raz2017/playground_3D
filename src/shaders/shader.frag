#version 460

// Fragment stage: sample material textures, accumulate scene lighting, and tone-map the result.
// Its inputs come from the vertex stage; set 0 contains the texture descriptor array.

// shaderc compiles this GLSL to SPIR-V. Non-uniform indexing allows fragments
// in a shader invocation group to choose different entries in the texture array.
// Buffer references and scalar layout must also be enabled on the Vulkan device.
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// These locations match the vertex shader outputs. Most values are interpolated
// over the triangle; the flat material index stays constant for the primitive.
// fragColor at output location 0 is written to the active color attachment.
layout(location = 0) in vec3 inFragW;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec3 inNormal;
layout(location = 3) in vec2 inUV;
layout (location = 4) in flat uint inMaterialIndex;
layout(location = 0) out vec4 fragColor;

// The same push-constant layout is declared in the vertex shader and in Rust.
// Addresses identify GPU buffers; light counts identify contiguous light groups.
layout(push_constant, scalar) uniform FrameConstants
{
    uint64_t vertexBufferAddress;
    uint64_t materialBufferAddress;
    uint64_t renderItemBufferAddress;
    uint64_t lightsBufferAddress;
    vec3 camPosition;
	uint numDirLights;
	uint numPointLights;
	uint numSpotLights;
} frameConsts;

// Rust writes image views and samplers into descriptor set 0, binding 0. A
// sampler2D combines image access with filtering and wrapping rules. This array
// lets each material choose textures by index instead of binding one per draw.
layout(set = 0, binding = 0) uniform sampler2D textures[];

// Scalar-layout fields correspond to the Rust Material uploaded to the GPU.
// Indices refer to descriptor-array entries; the importer provides fallbacks.
struct Material
{
    vec4 baseColor;
	float roughness;
    uint colorTextureIndex;
    uint metallicRoughnessTextureIndex;
};

// Interpret a GPU device address as a read-only array of Material records.
layout(buffer_reference, scalar) readonly buffer MaterialPtr
{
    Material materials[];
};


// Light records match Rust's Light layout. The CPU groups them by kind before
// upload: directional, then point, then spot. Directions and positions are world-space.
struct Light
{
	uint type;
	vec3 position;
	vec3 color;
	vec3 direction;
	float intensity;
	float intensityFactor;
	float range;
	float innerConeAngle;
	float outerConeAngle;
};

layout(buffer_reference, scalar) readonly buffer LightsPtr
{
    Light lights[];
};

// Temporary values shared by the per-light calculations for this fragment.
// All directions used in the lighting calculations are in world space.
struct ShadeInfo
{
	vec3 surfaceColor;
	vec4 texColor;
	float shinyness;
	float specularStrength;
	vec3 normal;
	vec3 viewDir;
	vec3 lightDir;
};


// Apply inverse-square falloff with a smooth cutoff at the light range.
// The small denominator avoids division by zero near a light. The window brings
// the result smoothly to zero at the range, rather than cutting off abruptly.
float attenuate(float lightDistance, float range)
{
	float inverseSquare = 1.0 / max(pow(lightDistance, 2), 0.0001);
	float window = pow(1.0 - pow(clamp(lightDistance / range, 0.0, 1.0), 4), 2);
	float attenuation = inverseSquare * window;
	return attenuation;
}

// Estimate the highlight from the halfway direction and material shininess.
// A halfway direction between light and camera gives a Blinn-Phong-style
// highlight. A larger exponent concentrates the highlight into a smaller area.
float specular(ShadeInfo shadeInfo)
{
	vec3 halfwayDir = normalize(shadeInfo.lightDir + shadeInfo.viewDir);
	float NdotH = max(dot(shadeInfo.normal, halfwayDir), 0);
	float m = mix(2.0, 128.0, shadeInfo.shinyness);
	float spec = pow(NdotH, m);
	return spec;
}

// Add one light's diffuse and specular contributions to the accumulated color.
// The normal/light dot product is strongest when they face the same way and
// clamped to zero for the back side. `inout` adds to the caller's accumulated light.
void lightFragment(Light light, inout vec3 litFragment, ShadeInfo shadeInfo, float attenuation)
{
	float d = max(dot(shadeInfo.normal, shadeInfo.lightDir), 0);
	float intensity = light.intensity * light.intensityFactor / 683.0; // convert from physical units
	vec3 radiance = light.color * attenuation * intensity;
	vec3 diffuse = shadeInfo.surfaceColor * radiance * d;
	float specularFactor = specular(shadeInfo);
	vec3 specularColor = specularFactor * radiance * shadeInfo.specularStrength;
	litFragment += diffuse + specularColor;
}

// Compress bright linear lighting values into a displayable range.
vec3 PBRNeutralToneMapping( vec3 color ) {
  const float startCompression = 0.8 - 0.04;
  const float desaturation = 0.15;

  float x = min(color.r, min(color.g, color.b));
  float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
  color -= offset;

  float peak = max(color.r, max(color.g, color.b));
  if (peak < startCompression) return color;

  const float d = 1. - startCompression;
  float newPeak = 1. - d * d / (peak + d - startCompression);
  color *= newPeak / peak;

  float g = 1. - 1. / (desaturation * (peak - newPeak) + 1.);
  return mix(color, newPeak * vec3(1, 1, 1), g);
}

// Fetch the material and lights, shade this fragment, and write its final color.
void main()
{
    // Convert the pushed GPU address to a buffer reference, then fetch this
    // primitive's material using the index passed from the vertex shader.
    MaterialPtr matBuff = MaterialPtr(frameConsts.materialBufferAddress);
    Material material = matBuff.materials[inMaterialIndex];

	ShadeInfo shadeInfo;
    // UV coordinates select a point on each image. nonuniformEXT tells the
    // compiler that texture indices can differ between shader invocations.
    // Base-color sRGB images are decoded to linear RGB by texture sampling.
    shadeInfo.texColor = texture(textures[nonuniformEXT(material.colorTextureIndex)], inUV);
	shadeInfo.surfaceColor = inColor * shadeInfo.texColor.rgb * material.baseColor.rgb;
	// Interpolation changes vector lengths, so normalize before dot products.
	// View direction points from the fragment toward the camera.
	shadeInfo.normal = normalize(inNormal);
	shadeInfo.viewDir = normalize(frameConsts.camPosition - inFragW);
	// glTF stores roughness in the green channel of the metallic-roughness
	// texture. This lesson converts roughness into an approximate shininess.
	vec3 ormColor = texture(textures[nonuniformEXT(material.metallicRoughnessTextureIndex)], inUV).rgb;
	float roughness = material.roughness * ormColor.g;
	shadeInfo.shinyness = 1.0 - roughness;
	shadeInfo.specularStrength = pow(shadeInfo.shinyness, 2.0) * 2.0;

	vec3 litColor = vec3(0);
    LightsPtr lightsBuff = LightsPtr(frameConsts.lightsBufferAddress);

	// Directional lights have a constant direction and no distance falloff.
	// The buffer is sorted into groups; lightIdx tracks each group's start.
	uint lightIdx = 0;
	for (uint i = 0; i < frameConsts.numDirLights; ++i)
	{
		Light light = lightsBuff.lights[lightIdx + i];
		shadeInfo.lightDir = -light.direction;
		lightFragment(light, litColor, shadeInfo, 1.0);
	}
	lightIdx += frameConsts.numDirLights;

	// Point lights emit from a position; their contribution falls with distance.
	for (uint i = 0; i < frameConsts.numPointLights; ++i)
	{
		Light light = lightsBuff.lights[lightIdx + i];
		vec3 L = light.position - inFragW; // vector from fragment to light position
		float lightDistance = length(L);
		L = L / max(lightDistance, 0.0001);
		shadeInfo.lightDir = L;
		float attenuation = attenuate(lightDistance, light.range);
		lightFragment(light, litColor, shadeInfo, attenuation);
	}
	lightIdx += frameConsts.numPointLights;

	// Spot lights also fade between inner and outer cone angles. Dot products
	// compare the fragment direction against the light's forward direction.
	for (uint i = 0; i < frameConsts.numSpotLights; ++i)
	{
		Light light = lightsBuff.lights[lightIdx + i];
		vec3 L = light.position - inFragW; // vector from fragment to light position
		float lightDistance = length(L);
		L = L / max(lightDistance, 0.0001);
		shadeInfo.lightDir = L;

		float attenuation = attenuate(lightDistance, light.range);
		float cosS = dot(-L, light.direction);
		float cosU = cos(light.outerConeAngle);
		float cosP = cos(light.innerConeAngle);
		float t = clamp((cosS - cosU) / max(cosP - cosU, 0.0001), 0, 1);
		float cone = smoothstep(0.0, 1.0, t);
		lightFragment(light, litColor, shadeInfo, attenuation * cone);
	}
	lightIdx += frameConsts.numSpotLights;

    // A small constant ambient term keeps unlit surfaces from becoming fully black.
	litColor += vec3(0.01) * shadeInfo.surfaceColor;

	// Lighting can exceed 1.0. Exposure scales it, then tone mapping compresses
	// bright values before writing to the color attachment. The alpha channel
	// comes from the sampled base-color texture.
	// exposure and tonemapping
	float exposure = 0.4;
	vec3 c = litColor * exposure;
	//vec3 tonemapped = c / (1.0 + c);
	//vec3 tonemapped = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
	vec3 tonemapped = PBRNeutralToneMapping(c);

	fragColor = vec4(tonemapped, shadeInfo.texColor.a);
}