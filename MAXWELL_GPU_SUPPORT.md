# Maxwell GPU Support for Speaches

Enable GPU acceleration for NVIDIA Maxwell GPUs (GTX 900 series, GTX TITAN X) with faster-whisper speech recognition.

## Overview

This branch provides GPU acceleration support for older NVIDIA Maxwell architecture GPUs (compute capability 5.2) that are not supported by pre-compiled CTranslate2 binaries.

### Supported GPUs

- **GTX TITAN X (Maxwell)**
- **GTX 980 Ti**
- **GTX 980**
- **GTX 970**
- **GTX 960**
- All Maxwell GPUs with compute capability 5.2

## Why This Fork Exists

### The Problem

Pre-compiled CTranslate2 PyPI packages only include CUDA kernel code for compute capability 6.0+ (Pascal and newer GPUs). When running on Maxwell GPUs, you'll encounter:

```
RuntimeError: cudaErrorNoKernelImageForDevice: no kernel image is available for execution on the device
```

This error means the pre-compiled binaries don't contain the specific GPU code needed for Maxwell architecture, even though Maxwell GPUs fully support CUDA 11.8.

### The Solution

Build CTranslate2 from source with explicit Maxwell support by compiling with:
- `-DCUDA_ARCH_LIST="5.2"`
- `-DCMAKE_CUDA_ARCHITECTURES=52`

This ensures the compiled library includes the necessary CUDA kernels for Maxwell GPUs.

## Quick Start

### Prerequisites

- Docker with NVIDIA Container Toolkit
- NVIDIA GPU driver ≥ 418.39 (supports CUDA 10.1+)
- Maxwell GPU (compute capability 5.2)

### Build the Image

```bash
docker build -f Dockerfile.maxwell -t speaches:maxwell .
```

**Build time**: ~20-30 minutes (compiling CTranslate2 from source)

### Run the Container

```bash
docker run -d \
  --name speaches \
  --gpus all \
  --restart unless-stopped \
  -p 8000:8000 \
  -v hf-hub-cache:/home/ubuntu/.cache/huggingface/hub \
  speaches:maxwell
```

### Test GPU Acceleration

```bash
# Check GPU is detected
nvidia-smi

# Transcribe audio
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@your-audio.mp3" \
  -F "model=Systran/faster-distil-whisper-large-v3" \
  -F "language=en" \
  -F "response_format=text"
```

## Technical Details

### Multi-Stage Docker Build

The `Dockerfile.maxwell` uses a multi-stage build to compile CTranslate2 from source while keeping the runtime image small:

**Stage 1: Builder (CUDA 11.8 Devel)**
- Installs build dependencies (CMake, GCC, Python dev packages)
- Clones CTranslate2 v3.24.0 source code
- Compiles with Maxwell support flags
- Builds Python 3.12 wheel

**Stage 2: Runtime (CUDA 11.8 Runtime)**
- Copies compiled library and wheel from builder
- Installs Speaches with UV package manager
- Final image size: ~5.7GB

### Key Configuration Changes

1. **CTranslate2 Version**: v3.24.0 (better Maxwell support than v4.x)
2. **CUDA Version**: 11.8 (full Maxwell ecosystem support)
3. **cuDNN Version**: 8.x (compatible with CUDA 11.8)
4. **OpenMP Runtime**: System OpenMP instead of Intel MKL
5. **Python Version**: 3.12 for wheel compatibility

### Dependencies Pinned

In `pyproject.toml`:
```toml
dependencies = [
    "ctranslate2==4.4.0",  # Will be replaced with custom-built v3.24.0
    # ... other dependencies
]
```

The Dockerfile removes the ctranslate2 dependency during build and installs the custom-built wheel instead.

## Common Issues and Solutions

### Issue: Build Fails with "Intel OpenMP not found"

**Solution**: The Dockerfile uses `-DOPENMP_RUNTIME=COMP` to use system OpenMP instead of Intel MKL.

### Issue: Python Version Mismatch

**Solution**: The builder stage installs Python 3.12 explicitly to match the runtime environment.

### Issue: Driver Too Old

**Error**: `CUDA driver version is insufficient`

**Solution**: Update NVIDIA driver to ≥ 418.39. Check compatibility:
```bash
nvidia-smi | grep "Driver Version"
```

### Issue: Still Getting Kernel Error After Build

**Possible causes**:
1. Wrong image being used (check `docker images`)
2. Build didn't complete successfully (check build logs)
3. GPU not passed to container (verify `--gpus all` flag)

## Performance Expectations

- **GTX TITAN X (12GB)**: ~2-3x faster than CPU transcription
- **Memory Usage**: ~2-4GB VRAM for large-v3 models
- **Throughput**: Real-time factor 0.1-0.3 (10-30x faster than audio duration)

## Comparison with CPU Mode

| Aspect | Maxwell GPU | CPU Mode |
|--------|-------------|----------|
| Speed | 2-3x faster | Baseline |
| Power | 150-250W | 65-95W |
| Setup | Complex build | Simple pull |
| Compatibility | Maxwell only | Universal |

## Why Maxwell Support Matters

Despite being released in 2014-2015, Maxwell GPUs:
- Still have significant VRAM (6-12GB on high-end models)
- Are widely available in budget workstations
- Support CUDA 11.8 fully
- Provide meaningful acceleration over CPU

However, NVIDIA ended Maxwell support in October 2025, so this solution has a limited lifespan.

## Troubleshooting

### Enable Debug Logging

```bash
docker logs -f speaches
```

### Monitor GPU Usage

```bash
watch -n 1 nvidia-smi
```

### Check CTranslate2 Version in Container

```bash
docker exec speaches python3 -c "import ctranslate2; print(ctranslate2.__version__)"
```

Should output: `3.24.0`

### Verify GPU Compute Capability

```bash
nvidia-smi --query-gpu=compute_cap --format=csv
```

Should output: `5.2` for Maxwell GPUs

## Contributing

If you encounter issues with this build:

1. Check if your GPU is Maxwell architecture (compute capability 5.2)
2. Verify NVIDIA driver version supports CUDA 11.8
3. Review Docker build logs for compilation errors
4. Test with CPU mode first to isolate GPU-specific issues

## License

Same as the original Speaches project. See main repository for license details.

## Acknowledgments

- Original [Speaches](https://github.com/speaches-ai/speaches) project
- [CTranslate2](https://github.com/OpenNMT/CTranslate2) for efficient transformer inference
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for Whisper model optimization

## SEO Keywords

Maxwell GPU support, GTX 980 CUDA, GTX TITAN X machine learning, compute capability 5.2, CTranslate2 Maxwell, faster-whisper old GPU, CUDA 11.8 Maxwell, speech recognition old NVIDIA GPU, Whisper Maxwell GPU, GTX 900 series AI, legacy GPU deep learning, compile CTranslate2 source
