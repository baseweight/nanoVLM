fn main() {
    println!("cargo::rerun-if-env-changed=EXECUTORCH_RS_EXECUTORCH_LIB_DIR");

    let libs_dir = std::env::var("EXECUTORCH_RS_EXECUTORCH_LIB_DIR")
        .expect("EXECUTORCH_RS_EXECUTORCH_LIB_DIR is not set");

    println!("cargo::warning=Linking ExecuTorch operators from: {}", libs_dir);

    // Link portable operators (core operators needed by all models)
    // Note: Order matters! ops_lib registers operators and depends on kernels
    println!("cargo::rustc-link-search=native={}/kernels/portable/", libs_dir);
    println!("cargo::rustc-link-lib=static:+whole-archive=portable_ops_lib");
    println!("cargo::rustc-link-lib=static:+whole-archive=portable_kernels");

    // Link optimized operators (CPU-optimized implementations)
    println!("cargo::rustc-link-search=native={}/kernels/optimized/", libs_dir);
    println!("cargo::rustc-link-lib=static:+whole-archive=optimized_kernels");
    println!("cargo::rustc-link-lib=static:+whole-archive=optimized_ops_lib");
    println!("cargo::rustc-link-lib=static:+whole-archive=cpublas");
    println!("cargo::rustc-link-lib=static:+whole-archive=eigen_blas");

    // Link XNNPack backend and dependencies
    println!("cargo::rustc-link-search=native={}/backends/xnnpack/", libs_dir);
    println!("cargo::rustc-link-search=native={}/backends/xnnpack/third-party/XNNPACK/", libs_dir);
    println!("cargo::rustc-link-search=native={}/backends/xnnpack/third-party/cpuinfo/", libs_dir);
    println!("cargo::rustc-link-search=native={}/backends/xnnpack/third-party/pthreadpool/", libs_dir);

    println!("cargo::rustc-link-lib=static:+whole-archive=xnnpack_backend");
    println!("cargo::rustc-link-lib=static:+whole-archive=XNNPACK");
    println!("cargo::rustc-link-lib=static:+whole-archive=xnnpack-microkernels-prod");
    println!("cargo::rustc-link-lib=static:+whole-archive=cpuinfo");
    println!("cargo::rustc-link-lib=static:+whole-archive=pthreadpool");

    // Link threadpool extension (required by xnnpack_backend)
    println!("cargo::rustc-link-search=native={}/extension/threadpool/", libs_dir);
    println!("cargo::rustc-link-lib=static:+whole-archive=extension_threadpool");
}
