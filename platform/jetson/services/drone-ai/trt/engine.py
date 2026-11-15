"""A TensorRT engine driven with torch tensors (no pycuda): load a plan, one execution context per optimisation
profile, bind torch buffers by address, run on torch's current CUDA stream. The contexts of all engines share ONE
scratch buffer (they never run at the same time), sized for the largest profile of any engine."""
import mmap

import torch
import tensorrt as trt

LOGGER = trt.Logger(trt.Logger.WARNING)
TORCH_DTYPE = {
    trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.BF16: torch.bfloat16,
    trt.DataType.INT32: torch.int32, trt.DataType.INT64: torch.int64, trt.DataType.BOOL: torch.bool,
    trt.DataType.INT8: torch.int8, trt.DataType.UINT8: torch.uint8,
}


class Scratch:
    """the activation memory shared by every context that is given this object"""
    def __init__(self):
        self.buf = None

    def ensure(self, nbytes):
        if self.buf is None or self.buf.numel() < nbytes:
            self.buf = None                          # free the old one first
            self.buf = torch.empty(nbytes + 256, dtype=torch.uint8, device="cuda")
        return self.buf

    @property
    def ptr(self):
        return (self.buf.data_ptr() + 255) // 256 * 256

    @property
    def size(self):
        return self.buf.numel() - 256


class Engine:
    def __init__(self, plan_path, scratch=None):
        self.runtime = trt.Runtime(LOGGER)
        with open(plan_path, "rb") as f:
            # mapped, not read: a 2 GB plan as bytes would be a second copy in RAM next to the weights TensorRT puts on the GPU
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                self.engine = self.runtime.deserialize_cuda_engine(mm)
        if self.engine is None:
            raise RuntimeError(f"cannot load {plan_path}")
        e = self.engine
        self.inputs = [e.get_tensor_name(i) for i in range(e.num_io_tensors)
                       if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.INPUT]
        self.outputs = [e.get_tensor_name(i) for i in range(e.num_io_tensors)
                        if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT]
        self.scratch = scratch or Scratch()
        self.scratch.ensure(e.device_memory_size_v2)
        self.contexts = {}
        self.bound = {}

    def context(self, profile=0):
        if profile not in self.contexts:
            ctx = self.engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
            ctx.set_optimization_profile_async(profile, torch.cuda.current_stream().cuda_stream)
            self.contexts[profile] = ctx
            self.bound[profile] = set()
        return self.contexts[profile]

    def dtype(self, name):
        return TORCH_DTYPE[self.engine.get_tensor_dtype(name)]

    def run(self, feeds, profile=0, outputs=None, static=()):
        """feeds: {input name: contiguous cuda tensor of the engine's dtype}. -> {output name: tensor}.
        `outputs` may hand in preallocated buffers (their shape must match). Inputs named in `static` keep their
        address and shape between calls (the KV cache): they are bound once per context."""
        ctx = self.context(profile)
        bound = self.bound[profile]
        for name in self.inputs:
            if name in static and name in bound:
                continue
            t = feeds[name]
            if t.dtype != self.dtype(name):
                raise TypeError(f"{name}: got {t.dtype}, engine wants {self.dtype(name)}")
            ctx.set_input_shape(name, tuple(t.shape))
            ctx.set_tensor_address(name, t.data_ptr())
            if name in static:
                bound.add(name)
        out = {}
        for name in self.outputs:
            shape = tuple(ctx.get_tensor_shape(name))
            buf = (outputs or {}).get(name)
            if buf is None or tuple(buf.shape) != shape:
                buf = torch.empty(shape, dtype=self.dtype(name), device="cuda")
            ctx.set_tensor_address(name, buf.data_ptr())
            out[name] = buf
        need = ctx.update_device_memory_size_for_shapes()
        if need > self.scratch.size:
            raise RuntimeError(f"scratch of {self.scratch.size} bytes, this call needs {need}")
        ctx.set_device_memory(self.scratch.ptr, self.scratch.size)
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return out
