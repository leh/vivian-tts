// Compile the same loop twice on x86-64. Keep the feature check outside
// the loop and the rest of the binary compatible with older processors.
macro_rules! kernel {
    (fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        fn $name($($arg: $ty),*) {
            #[inline(always)]
            fn portable($($arg: $ty),*) $body

            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn wide($($arg: $ty),*) {
                    portable($($arg),*)
                }
                // SAFETY: both required features were checked above.
                unsafe { wide($($arg),*) }
                return;
            }
            portable($($arg),*)
        }
    };
}

pub(crate) use kernel;
