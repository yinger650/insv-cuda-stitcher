// Compare the GL and CUDA samples for identical normalized UVs on this GPU.
#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
constexpr int lens_width = 2880, lens_height = 2880, count = 8192;

void expect(bool okay, const char* what) {
    if (okay) return;
    std::fprintf(stderr, "%s failed\n", what);
    std::exit(1);
}

void check(cudaError_t status) { expect(status == cudaSuccess, cudaGetErrorString(status)); }

GLuint compile(GLenum kind, const char* source) {
    GLuint shader = glCreateShader(kind);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint compiled = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (!compiled) {
        char log[1024];
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::fprintf(stderr, "%s\n", log);
    }
    expect(compiled, "GL shader compile");
    return shader;
}

GLuint texture(int unit, GLenum internal, GLenum format, GLenum type, int width, int height,
               const void* data, GLint filter) {
    GLuint texture_id;
    glGenTextures(1, &texture_id);
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_2D, texture_id);
    glTexImage2D(GL_TEXTURE_2D, 0, internal, width, height, 0, format, type, data);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    return texture_id;
}

std::vector<float> sample_gl(const std::vector<unsigned char>& pixels, const std::vector<float2>& uv) {
    const auto query_devices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(eglGetProcAddress("eglQueryDevicesEXT"));
    const auto device_display = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
    EGLDeviceEXT devices[8];
    EGLint ndevices = 0;
    expect(query_devices && device_display && query_devices(8, devices, &ndevices) && ndevices,
           "EGL devices");
    EGLDisplay display = device_display(EGL_PLATFORM_DEVICE_EXT, devices[0], nullptr);
    expect(display != EGL_NO_DISPLAY && eglInitialize(display, nullptr, nullptr), "EGL init");
    expect(eglBindAPI(EGL_OPENGL_API), "OpenGL API binding");
    const EGLint choose[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
    EGLConfig config;
    EGLint nconfigs;
    expect(eglChooseConfig(display, choose, &config, 1, &nconfigs) && nconfigs, "EGL config");
    const EGLint dimensions[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
    EGLSurface surface = eglCreatePbufferSurface(display, config, dimensions);
    EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, nullptr);
    expect(surface != EGL_NO_SURFACE && context != EGL_NO_CONTEXT &&
           eglMakeCurrent(display, surface, surface, context), "EGL context");
    std::printf("GL renderer: %s\n", glGetString(GL_RENDERER));
    const GLuint vertex = compile(GL_VERTEX_SHADER, R"(#version 330
        void main() {
            const vec2 vertices[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
            gl_Position = vec4(vertices[gl_VertexID], 0, 1);
        })");
    const GLuint fragment = compile(GL_FRAGMENT_SHADER, R"(#version 330
        uniform sampler2D coordinates;
        uniform sampler2D lens;
        out float outputValue;
        void main() {
            vec2 uv = texelFetch(coordinates, ivec2(int(gl_FragCoord.x), 0), 0).xy;
            outputValue = texture(lens, uv).x;
        })");
    const GLuint program = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    GLint linked;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    expect(linked, "GL shader link");
    glUseProgram(program);
    glUniform1i(glGetUniformLocation(program, "lens"), 0);
    glUniform1i(glGetUniformLocation(program, "coordinates"), 1);
    texture(0, GL_R8, GL_RED, GL_UNSIGNED_BYTE, lens_width, lens_height, pixels.data(), GL_LINEAR);
    texture(1, GL_RG32F, GL_RG, GL_FLOAT, count, 1, uv.data(), GL_NEAREST);
    const GLuint target = texture(2, GL_R32F, GL_RED, GL_FLOAT, count, 1, nullptr, GL_NEAREST);
    GLuint vao, fbo;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
    expect(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "GL framebuffer");
    glViewport(0, 0, count, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    std::vector<float> samples(count);
    glReadPixels(0, 0, count, 1, GL_RED, GL_FLOAT, samples.data());
    expect(glGetError() == GL_NO_ERROR, "GL draw/read");
    eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroySurface(display, surface);
    eglDestroyContext(display, context);
    eglTerminate(display);
    return samples;
}

__global__ void filter(cudaTextureObject_t texture, const float2* uv, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = tex2D<float>(texture, uv[i].x, uv[i].y);
}

std::vector<float> sample_cuda(const std::vector<unsigned char>& pixels, const std::vector<float2>& uv) {
    cudaArray_t array;
    const auto format = cudaCreateChannelDesc<unsigned char>();
    check(cudaMallocArray(&array, &format, lens_width, lens_height));
    check(cudaMemcpy2DToArray(array, 0, 0, pixels.data(), lens_width, lens_width, lens_height,
                              cudaMemcpyHostToDevice));
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array;
    cudaTextureDesc sampler{};
    sampler.normalizedCoords = true;
    sampler.filterMode = cudaFilterModeLinear;
    sampler.readMode = cudaReadModeNormalizedFloat;
    sampler.addressMode[0] = sampler.addressMode[1] = cudaAddressModeClamp;
    cudaTextureObject_t texture;
    check(cudaCreateTextureObject(&texture, &resource, &sampler, nullptr));
    float2* d_uv;
    float* d_output;
    check(cudaMalloc(&d_uv, count * sizeof(float2)));
    check(cudaMalloc(&d_output, count * sizeof(float)));
    check(cudaMemcpy(d_uv, uv.data(), count * sizeof(float2), cudaMemcpyHostToDevice));
    filter<<<(count + 127) / 128, 128>>>(texture, d_uv, d_output);
    check(cudaGetLastError());
    std::vector<float> samples(count);
    check(cudaMemcpy(samples.data(), d_output, count * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaFree(d_output));
    check(cudaFree(d_uv));
    check(cudaDestroyTextureObject(texture));
    check(cudaFreeArray(array));
    return samples;
}
} // namespace

int main() {
    std::mt19937 rng(501);
    std::vector<unsigned char> pixels(size_t(lens_width) * lens_height);
    for (auto& value : pixels) value = rng() & 255;
    std::uniform_real_distribution<float> coordinate(0, 1);
    std::vector<float2> uv(count);
    for (auto& point : uv) point = make_float2(coordinate(rng), coordinate(rng));
    const auto gl = sample_gl(pixels, uv);
    const auto cuda = sample_cuda(pixels, uv);
    unsigned differ = 0;
    float maximum = 0;
    for (int i = 0; i < count; ++i) {
        const float difference = std::abs(gl[i] - cuda[i]);
        if (!difference) continue;
        if (differ++ < 8) std::printf("%.9g %.9g: GL %.9g CUDA %.9g\n", uv[i].x, uv[i].y, gl[i], cuda[i]);
        maximum = std::max(maximum, difference);
    }
    std::printf("%u/%d samples differ, max %.9g (%.5f in 8-bit levels)\n",
                differ, count, maximum, maximum * 255.0f);
}
