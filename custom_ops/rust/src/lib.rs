//! SnakeFused — fused Snake activation custom op for ONNX Runtime (CPU).
//!
//! Rust port of `../snake_fused_op.c` (kept unchanged as the reference and
//! rollback). Computes, per channel c:
//!
//!   y = x + sin^2(alpha_c * x) / alpha_c
//!
//! replacing the 5-op chain Mul -> Sin -> Pow(2) -> Mul(1/alpha) -> Add in
//! the DACVAE decoder graph with a single pass. The vectorized sin uses the
//! same SLEEF-style minimax polynomial coefficients and the same FMA
//! operation order as the C version, so results match it to float rounding.
//!
//! Parallelism is delegated to the session's intra-op thread pool via
//! KernelContext_ParallelFor: this library never creates its own threads.
//!
//! CPU dispatch: AVX-512 path when the host supports it (checked at kernel
//! creation), otherwise a portable scalar path (still one fused pass).
//! Baseline ISA is x86-64-v3 (see .cargo/config.toml), like the C build.
//!
//! Registration: ORT calls RegisterCustomOps() when the library is loaded
//! via SessionOptions.register_custom_ops_library(). Domain "irodori.custom".

use std::ffi::{c_char, c_void};
use std::ptr;

/* ------------------------------------------------------------------ */
/* ORT C API surface (ORT_API_VERSION 32, onnxruntime 1.32.0)          */
/*                                                                     */
/* Only the entries used by this op are given typed indices. The       */
/* indices were taken from offsetof() against the bundled headers      */
/* (custom_ops/include/onnxruntime_c_api.h): sizeof(OrtApi) = 3432     */
/* bytes = 429 function-pointer slots.                                 */
/* ------------------------------------------------------------------ */

const ORT_API_VERSION: u32 = 32;
const ORT_FAIL: i32 = 1;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: i32 = 1;
const INPUT_OUTPUT_REQUIRED: i32 = 0;
const ORT_MEM_TYPE_DEFAULT: i32 = 0;

type OrtStatusPtr = *mut c_void;

#[repr(C)]
struct OrtApi {
    slots: [usize; 429],
}

const IDX_CREATE_STATUS: usize = 0; // offsetof 0
const IDX_CREATE_CUSTOM_OP_DOMAIN: usize = 26; // offsetof 208
const IDX_CUSTOM_OP_DOMAIN_ADD: usize = 27; // offsetof 216
const IDX_ADD_CUSTOM_OP_DOMAIN: usize = 28; // offsetof 224
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51; // offsetof 408
const IDX_GET_TENSOR_ELEMENT_TYPE: usize = 60; // offsetof 480
const IDX_GET_DIMENSIONS_COUNT: usize = 61; // offsetof 488
const IDX_GET_DIMENSIONS: usize = 62; // offsetof 496
const IDX_GET_TENSOR_SHAPE_ELEMENT_COUNT: usize = 64; // offsetof 512
const IDX_GET_TENSOR_TYPE_AND_SHAPE: usize = 65; // offsetof 520
const IDX_KERNEL_CONTEXT_GET_INPUT: usize = 90; // offsetof 720
const IDX_KERNEL_CONTEXT_GET_OUTPUT: usize = 91; // offsetof 728
const IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99; // offsetof 792
const IDX_KERNEL_CONTEXT_PARALLEL_FOR: usize = 274; // offsetof 2192
const IDX_GET_TENSOR_DATA: usize = 378; // offsetof 3024

type FnCreateStatus = unsafe extern "C" fn(i32, *const c_char) -> OrtStatusPtr;
type FnCreateCustomOpDomain =
    unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> OrtStatusPtr;
type FnCustomOpDomainAdd = unsafe extern "C" fn(*mut c_void, *const OrtCustomOp) -> OrtStatusPtr;
type FnAddCustomOpDomain = unsafe extern "C" fn(*mut c_void, *mut c_void) -> OrtStatusPtr;
type FnGetTensorMutableData = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> OrtStatusPtr;
type FnGetTensorElementType = unsafe extern "C" fn(*const c_void, *mut i32) -> OrtStatusPtr;
type FnGetDimensionsCount = unsafe extern "C" fn(*const c_void, *mut usize) -> OrtStatusPtr;
type FnGetDimensions = unsafe extern "C" fn(*const c_void, *mut i64, usize) -> OrtStatusPtr;
type FnGetTensorShapeElementCount = unsafe extern "C" fn(*const c_void, *mut usize) -> OrtStatusPtr;
type FnGetTensorTypeAndShape = unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> OrtStatusPtr;
type FnKernelContextGetInput =
    unsafe extern "C" fn(*const c_void, usize, *mut *const c_void) -> OrtStatusPtr;
type FnKernelContextGetOutput =
    unsafe extern "C" fn(*mut c_void, usize, *const i64, usize, *mut *mut c_void) -> OrtStatusPtr;
type FnReleaseTensorTypeAndShapeInfo = unsafe extern "C" fn(*mut c_void);
type FnKernelContextParallelFor = unsafe extern "C" fn(
    *const c_void,
    unsafe extern "C" fn(*mut c_void, usize),
    usize,
    usize,
    *mut c_void,
) -> OrtStatusPtr;
type FnGetTensorData = unsafe extern "C" fn(*const c_void, *mut *const c_void) -> OrtStatusPtr;

unsafe fn api_fn<F>(api: *const OrtApi, idx: usize) -> F {
    let slot = (*api).slots[idx];
    std::mem::transmute_copy(&slot)
}

unsafe fn create_status(api: *const OrtApi, msg: &str) -> OrtStatusPtr {
    // Messages are short string literals; append NUL for the C API.
    let mut buf = [0u8; 128];
    let bytes = msg.as_bytes();
    let n = bytes.len().min(buf.len() - 1);
    buf[..n].copy_from_slice(&bytes[..n]);
    let f: FnCreateStatus = api_fn(api, IDX_CREATE_STATUS);
    f(ORT_FAIL, buf.as_ptr() as *const c_char)
}

/* ------------------------------------------------------------------ */
/* Vectorized sin (AVX-512), SLEEF-style coefficients — same           */
/* coefficients and FMA order as the C version.                        */
/* ------------------------------------------------------------------ */

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
const SNAKE_INV_PIO2: f32 = 0.63661977236758134308f32; // 2/pi
#[cfg(target_arch = "x86_64")]
const SNAKE_PIO2_1: f32 = 1.5707962512969970703125f32; // pi/2 head
#[cfg(target_arch = "x86_64")]
const SNAKE_PIO2_2: f32 = 7.54978941586159635335e-08f32; // pi/2 tail

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn snake_sin_poly(r: __m512, z: __m512) -> __m512 {
    let mut p = _mm512_set1_ps(1.6059043836821615e-10f32);
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-2.5052108385441719e-08f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(2.7557319223985891e-06f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-1.9841269841269841e-04f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(8.3333333333333332e-03f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-1.6666666666666667e-01f32));
    _mm512_fmadd_ps(_mm512_mul_ps(r, z), p, r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn snake_cos_poly(z: __m512) -> __m512 {
    let mut p = _mm512_set1_ps(2.08767569878681e-09f32);
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-2.7557319223985893e-07f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(2.4801587301587300e-05f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-1.3888888888888889e-03f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(4.1666666666666664e-02f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-5.0000000000000000e-01f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(1.0f32));
    p
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn snake_vsinf(x: __m512) -> __m512 {
    let mut kf = _mm512_mul_ps(x, _mm512_set1_ps(SNAKE_INV_PIO2));
    let k = _mm512_cvtps_epi32(kf); // round-to-nearest-even
    kf = _mm512_cvtepi32_ps(k);
    let mut r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(SNAKE_PIO2_1), x);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(SNAKE_PIO2_2), r);
    let z = _mm512_mul_ps(r, r);
    let s = snake_sin_poly(r, z);
    let c = snake_cos_poly(z);
    let swap = _mm512_test_epi32_mask(k, _mm512_set1_epi32(1));
    let mut v = _mm512_mask_blend_ps(swap, s, c);
    let neg = _mm512_test_epi32_mask(k, _mm512_set1_epi32(2));
    let sign = _mm512_castsi512_ps(_mm512_set1_epi32(0x80000000u32 as i32));
    v = _mm512_mask_xor_ps(v, neg, v, sign);
    v
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn snake_row_avx512(x_row: &[f32], y_row: &mut [f32], a: f32, t_begin: usize, t_end: usize) {
    let ia = 1.0f32 / a;
    let av = _mm512_set1_ps(a);
    let iav = _mm512_set1_ps(ia);
    let mut t = t_begin;
    while t + 16 <= t_end {
        let v = _mm512_loadu_ps(x_row.as_ptr().add(t));
        let s = snake_vsinf(_mm512_mul_ps(v, av));
        let out = _mm512_fmadd_ps(_mm512_mul_ps(s, s), iav, v);
        _mm512_storeu_ps(y_row.as_mut_ptr().add(t), out);
        t += 16;
    }
    while t < t_end {
        let sv = (x_row[t] * a).sin();
        y_row[t] = x_row[t] + sv * sv * ia;
        t += 1;
    }
}

fn snake_row_scalar(x_row: &[f32], y_row: &mut [f32], a: f32, t_begin: usize, t_end: usize) {
    let ia = 1.0f32 / a;
    for t in t_begin..t_end {
        let sv = (x_row[t] * a).sin();
        y_row[t] = x_row[t] + sv * sv * ia;
    }
}

fn detect_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/* ------------------------------------------------------------------ */
/* Kernel                                                              */
/* ------------------------------------------------------------------ */

struct SnakeKernel {
    api: *const OrtApi,
    use_avx512: bool,
}

// The kernel state is read-only after creation (an API table pointer owned
// by ORT plus a dispatch flag), matching the C version's semantics.
unsafe impl Send for SnakeKernel {}
unsafe impl Sync for SnakeKernel {}

struct SnakeTask {
    x: *const f32,
    y: *mut f32,
    alpha: *const f32,
    c: i64,
    t: i64,
    splits: i64, // chunks per row
    chunk: i64,  // elements per chunk (except last)
    use_avx512: bool,
}

unsafe extern "C" fn snake_task_run(usr_data: *mut c_void, task_index: usize) {
    let task = &*(usr_data as *const SnakeTask);
    let row = task_index as i64 / task.splits;
    let part = task_index as i64 % task.splits;
    let t0 = part * task.chunk;
    let mut t1 = t0 + task.chunk;
    if t1 > task.t {
        t1 = task.t;
    }
    if t0 >= task.t {
        return;
    }
    let t_len = task.t as usize;
    let row_off = (row * task.t) as usize;
    let x_row = std::slice::from_raw_parts(task.x.add(row_off), t_len);
    let y_row = std::slice::from_raw_parts_mut(task.y.add(row_off), t_len);
    let a = *task.alpha.add((row % task.c) as usize);
    let (t0u, t1u) = (t0 as usize, t1 as usize);
    #[cfg(target_arch = "x86_64")]
    {
        if task.use_avx512 {
            snake_row_avx512(x_row, y_row, a, t0u, t1u);
            return;
        }
    }
    snake_row_scalar(x_row, y_row, a, t0u, t1u);
}

unsafe extern "C" fn snake_create_kernel_v2(
    _op: *const OrtCustomOp,
    api: *const OrtApi,
    _info: *const c_void,
    kernel_out: *mut *mut c_void,
) -> OrtStatusPtr {
    let kernel = Box::new(SnakeKernel {
        api,
        use_avx512: detect_avx512(),
    });
    *kernel_out = Box::into_raw(kernel) as *mut c_void;
    ptr::null_mut()
}

unsafe extern "C" fn snake_kernel_destroy(kernel: *mut c_void) {
    if !kernel.is_null() {
        drop(Box::from_raw(kernel as *mut SnakeKernel));
    }
}

unsafe fn compute_impl(kernel: &SnakeKernel, context: *mut c_void) -> OrtStatusPtr {
    let api = kernel.api;

    let get_input: FnKernelContextGetInput = api_fn(api, IDX_KERNEL_CONTEXT_GET_INPUT);
    let get_output: FnKernelContextGetOutput = api_fn(api, IDX_KERNEL_CONTEXT_GET_OUTPUT);
    let get_type_shape: FnGetTensorTypeAndShape = api_fn(api, IDX_GET_TENSOR_TYPE_AND_SHAPE);
    let get_elem_type: FnGetTensorElementType = api_fn(api, IDX_GET_TENSOR_ELEMENT_TYPE);
    let get_dims_count: FnGetDimensionsCount = api_fn(api, IDX_GET_DIMENSIONS_COUNT);
    let get_dims: FnGetDimensions = api_fn(api, IDX_GET_DIMENSIONS);
    let get_count: FnGetTensorShapeElementCount = api_fn(api, IDX_GET_TENSOR_SHAPE_ELEMENT_COUNT);
    let release_info: FnReleaseTensorTypeAndShapeInfo =
        api_fn(api, IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO);
    let get_data: FnGetTensorData = api_fn(api, IDX_GET_TENSOR_DATA);
    let get_mut_data: FnGetTensorMutableData = api_fn(api, IDX_GET_TENSOR_MUTABLE_DATA);
    let parallel_for: FnKernelContextParallelFor = api_fn(api, IDX_KERNEL_CONTEXT_PARALLEL_FOR);

    macro_rules! check {
        ($st:expr) => {
            let st = $st;
            if !st.is_null() {
                return st;
            }
        };
    }

    let mut x_val: *const c_void = ptr::null();
    let mut a_val: *const c_void = ptr::null();
    check!(get_input(context, 0, &mut x_val));
    check!(get_input(context, 1, &mut a_val));

    let mut x_info: *mut c_void = ptr::null_mut();
    let mut a_info: *mut c_void = ptr::null_mut();
    check!(get_type_shape(x_val, &mut x_info));
    let mut x_type: i32 = 0;
    check!(get_elem_type(x_info, &mut x_type));
    check!(get_type_shape(a_val, &mut a_info));
    let mut a_type: i32 = 0;
    check!(get_elem_type(a_info, &mut a_type));
    if x_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
        || a_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
    {
        release_info(x_info);
        release_info(a_info);
        return create_status(api, "SnakeFused: float32 inputs required");
    }
    let mut ndims: usize = 0;
    check!(get_dims_count(x_info, &mut ndims));
    let mut dims = vec![0i64; if ndims == 0 { 1 } else { ndims }];
    check!(get_dims(x_info, dims.as_mut_ptr(), ndims));
    let mut x_count: usize = 0;
    let mut a_count: usize = 0;
    check!(get_count(x_info, &mut x_count));
    check!(get_count(a_info, &mut a_count));
    release_info(x_info);
    release_info(a_info);

    if ndims < 2 || a_count == 0 || x_count == 0 {
        return create_status(api, "SnakeFused: bad input shapes");
    }
    let c = a_count as i64;
    let t = dims[ndims - 1];
    if t <= 0 || (x_count as i64) % t != 0 {
        return create_status(api, "SnakeFused: bad last dimension");
    }
    let rows = (x_count as i64) / t;
    // second-to-last dim must be C (batch) or C itself
    if dims[ndims - 2] != c && rows % c != 0 {
        return create_status(api, "SnakeFused: channel mismatch");
    }

    let mut y_val: *mut c_void = ptr::null_mut();
    check!(get_output(context, 0, dims.as_ptr(), ndims, &mut y_val));

    let mut x_ptr: *const c_void = ptr::null();
    let mut a_ptr: *const c_void = ptr::null();
    let mut y_ptr: *mut c_void = ptr::null_mut();
    check!(get_data(x_val, &mut x_ptr));
    check!(get_data(a_val, &mut a_ptr));
    check!(get_mut_data(y_val, &mut y_ptr));

    const K_CHUNK: i64 = 262144;
    let mut splits = (t + K_CHUNK - 1) / K_CHUNK;
    if splits < 1 {
        splits = 1;
    }
    let task = SnakeTask {
        x: x_ptr as *const f32,
        y: y_ptr as *mut f32,
        alpha: a_ptr as *const f32,
        c,
        t,
        splits,
        chunk: (t + splits - 1) / splits,
        use_avx512: kernel.use_avx512,
    };

    let total = (rows * splits) as usize;
    parallel_for(
        context,
        snake_task_run,
        total,
        total,
        &task as *const SnakeTask as *mut c_void,
    )
}

unsafe extern "C" fn snake_kernel_compute_v2(
    op_kernel: *mut c_void,
    context: *mut c_void,
) -> OrtStatusPtr {
    let kernel = &*(op_kernel as *const SnakeKernel);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compute_impl(kernel, context)
    })) {
        Ok(status) => status,
        Err(_) => create_status(kernel.api, "SnakeFused: internal panic"),
    }
}

/* ------------------------------------------------------------------ */
/* Op definition — field order matches struct OrtCustomOp in the       */
/* ORT 1.32 headers exactly (verified via offsetof: sizeof = 208).     */
/* ------------------------------------------------------------------ */

type GenericFn = unsafe extern "C" fn();

#[repr(C)]
struct OrtCustomOp {
    version: u32,
    create_kernel: Option<GenericFn>,
    get_name: unsafe extern "C" fn(*const OrtCustomOp) -> *const c_char,
    get_execution_provider_type: unsafe extern "C" fn(*const OrtCustomOp) -> *const c_char,
    get_input_type: unsafe extern "C" fn(*const OrtCustomOp, usize) -> i32,
    get_input_type_count: unsafe extern "C" fn(*const OrtCustomOp) -> usize,
    get_output_type: unsafe extern "C" fn(*const OrtCustomOp, usize) -> i32,
    get_output_type_count: unsafe extern "C" fn(*const OrtCustomOp) -> usize,
    kernel_compute: Option<GenericFn>,
    kernel_destroy: unsafe extern "C" fn(*mut c_void),
    get_input_characteristic: unsafe extern "C" fn(*const OrtCustomOp, usize) -> i32,
    get_output_characteristic: unsafe extern "C" fn(*const OrtCustomOp, usize) -> i32,
    get_input_memory_type: unsafe extern "C" fn(*const OrtCustomOp, usize) -> i32,
    get_variadic_input_min_arity: Option<GenericFn>,
    get_variadic_input_homogeneity: Option<GenericFn>,
    get_variadic_output_min_arity: Option<GenericFn>,
    get_variadic_output_homogeneity: Option<GenericFn>,
    create_kernel_v2: unsafe extern "C" fn(
        *const OrtCustomOp,
        *const OrtApi,
        *const c_void,
        *mut *mut c_void,
    ) -> OrtStatusPtr,
    kernel_compute_v2: unsafe extern "C" fn(*mut c_void, *mut c_void) -> OrtStatusPtr,
    infer_output_shape_fn: Option<GenericFn>,
    get_start_version: Option<GenericFn>,
    get_end_version: Option<GenericFn>,
    get_may_inplace: Option<GenericFn>,
    release_may_inplace: Option<GenericFn>,
    get_alias_map: Option<GenericFn>,
    release_alias_map: Option<GenericFn>,
}

unsafe extern "C" fn snake_get_name(_op: *const OrtCustomOp) -> *const c_char {
    b"SnakeFused\0".as_ptr() as *const c_char
}

unsafe extern "C" fn snake_get_execution_provider_type(_op: *const OrtCustomOp) -> *const c_char {
    ptr::null() // CPU execution provider
}

unsafe extern "C" fn snake_get_input_type(_op: *const OrtCustomOp, _index: usize) -> i32 {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
}

unsafe extern "C" fn snake_get_input_type_count(_op: *const OrtCustomOp) -> usize {
    2
}

unsafe extern "C" fn snake_get_output_type(_op: *const OrtCustomOp, _index: usize) -> i32 {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
}

unsafe extern "C" fn snake_get_output_type_count(_op: *const OrtCustomOp) -> usize {
    1
}

unsafe extern "C" fn snake_get_input_characteristic(_op: *const OrtCustomOp, _index: usize) -> i32 {
    INPUT_OUTPUT_REQUIRED
}

unsafe extern "C" fn snake_get_output_characteristic(
    _op: *const OrtCustomOp,
    _index: usize,
) -> i32 {
    INPUT_OUTPUT_REQUIRED
}

unsafe extern "C" fn snake_get_input_memory_type(_op: *const OrtCustomOp, _index: usize) -> i32 {
    ORT_MEM_TYPE_DEFAULT
}

static SNAKE_OP: OrtCustomOp = OrtCustomOp {
    version: ORT_API_VERSION,
    create_kernel: None,
    get_name: snake_get_name,
    get_execution_provider_type: snake_get_execution_provider_type,
    get_input_type: snake_get_input_type,
    get_input_type_count: snake_get_input_type_count,
    get_output_type: snake_get_output_type,
    get_output_type_count: snake_get_output_type_count,
    kernel_compute: None,
    kernel_destroy: snake_kernel_destroy,
    get_input_characteristic: snake_get_input_characteristic,
    get_output_characteristic: snake_get_output_characteristic,
    get_input_memory_type: snake_get_input_memory_type,
    get_variadic_input_min_arity: None,
    get_variadic_input_homogeneity: None,
    get_variadic_output_min_arity: None,
    get_variadic_output_homogeneity: None,
    create_kernel_v2: snake_create_kernel_v2,
    kernel_compute_v2: snake_kernel_compute_v2,
    infer_output_shape_fn: None,
    get_start_version: None,
    get_end_version: None,
    get_may_inplace: None,
    release_may_inplace: None,
    get_alias_map: None,
    release_alias_map: None,
};

/* ------------------------------------------------------------------ */
/* Registration                                                        */
/* ------------------------------------------------------------------ */

#[repr(C)]
pub struct OrtApiBase {
    get_api: unsafe extern "C" fn(u32) -> *const OrtApi,
    get_version_string: unsafe extern "C" fn() -> *const c_char,
}

#[no_mangle]
pub unsafe extern "C" fn RegisterCustomOps(
    options: *mut c_void,
    api_base: *const OrtApiBase,
) -> OrtStatusPtr {
    let api = ((*api_base).get_api)(ORT_API_VERSION);
    let create_domain: FnCreateCustomOpDomain = api_fn(api, IDX_CREATE_CUSTOM_OP_DOMAIN);
    let domain_add: FnCustomOpDomainAdd = api_fn(api, IDX_CUSTOM_OP_DOMAIN_ADD);
    let add_domain: FnAddCustomOpDomain = api_fn(api, IDX_ADD_CUSTOM_OP_DOMAIN);

    let mut domain: *mut c_void = ptr::null_mut();
    let status = create_domain(b"irodori.custom\0".as_ptr() as *const c_char, &mut domain);
    if !status.is_null() {
        return status;
    }
    let status = domain_add(domain, &SNAKE_OP);
    if !status.is_null() {
        return status;
    }
    add_domain(options, domain)
}
