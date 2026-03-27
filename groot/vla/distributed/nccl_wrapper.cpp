#include <nccl.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <assert.h>
#include <stdexcept>
#include <string>

void NCCL_CHECK(ncclResult_t result) {
    if (result != 0) {
        const char *error_str = ncclGetErrorString(result);
        throw std::runtime_error(std::string("NCCL error: ") + error_str);
    }
}

ncclDataType_t to_nccl_data_type(c10::ScalarType type) {
	switch (type) {
		case at::kFloat:
			return ncclDataType_t::ncclFloat;
		case at::kHalf:
			return ncclDataType_t::ncclHalf;
		case at::kDouble:
			return ncclDataType_t::ncclDouble;
		case at::kLong:
			return ncclDataType_t::ncclInt64;
		case at::kInt:
			return ncclDataType_t::ncclInt;
		case at::kChar:
			return ncclDataType_t::ncclChar;
		case at::kByte:
			return ncclDataType_t::ncclUint8;
		case at::kBool:
			return ncclDataType_t::ncclUint8;
		case at::kFloat8_e4m3fn:
			return ncclDataType_t::ncclUint8;
		case at::kFloat8_e5m2:
			return ncclDataType_t::ncclUint8;
		case at::kBFloat16:
			return ncclDataType_t::ncclBfloat16;
		default:
			TORCH_CHECK(false, "Unconvertible NCCL type ", type);
    }
}

torch::Tensor all_gather(
    torch::Tensor input_tensor,
    int64_t group_size,
    int64_t comm_int
) {
    torch::Tensor output_tensor = torch::empty({group_size * input_tensor.numel()}, input_tensor.options());

    size_t count = input_tensor.numel();
    ncclDataType_t dtype = to_nccl_data_type(input_tensor.scalar_type());
    ncclComm_t comm = reinterpret_cast<ncclComm_t>(comm_int);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    NCCL_CHECK(ncclAllGather(
        input_tensor.data_ptr(),
        output_tensor.data_ptr(),
        count,
        dtype,
        comm,
        stream
    ));

    return output_tensor;
}

void all_reduce(
    torch::Tensor sendbuff,
    torch::Tensor recvbuff,
    int64_t comm_int
) {
    size_t count = sendbuff.numel();
    ncclDataType_t dtype = to_nccl_data_type(sendbuff.scalar_type());
    ncclComm_t comm = reinterpret_cast<ncclComm_t>(comm_int);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    NCCL_CHECK(ncclAllReduce(
        sendbuff.data_ptr(),
        sendbuff.data_ptr(),
        count,
        dtype,
        ncclSum,
        comm,
        stream
    ));
}

TORCH_LIBRARY(nccl_wrapper, m) {
    m.def("all_gather(Tensor input_tensor, int group_size, int comm_int) -> Tensor");
    m.def("all_reduce(Tensor sendbuff, Tensor(a!) recvbuff, int comm_int) -> ()");
}

TORCH_LIBRARY_IMPL(nccl_wrapper, CUDA, m) {
    m.impl("all_gather", [](torch::Tensor input_tensor, int64_t group_size, int64_t comm_int) -> at::Tensor {
        return all_gather(input_tensor, group_size, comm_int);
    });

    m.impl("all_reduce", [](torch::Tensor sendbuff, torch::Tensor recvbuff, int64_t comm_int) {
        all_reduce(sendbuff, recvbuff, comm_int);
    });
}

TORCH_LIBRARY_IMPL(nccl_wrapper, Meta, m) {
    m.impl("all_gather", [](at::Tensor input_tensor, int64_t group_size, int64_t comm_int) -> at::Tensor {
        return at::empty({group_size * input_tensor.numel()}, input_tensor.options());
    });

    m.impl("all_reduce", [](at::Tensor sendbuff, at::Tensor recvbuff, int64_t comm_int) {
        recvbuff.set_(recvbuff);
    });
}