# Shared Rust target for the Linux build and its dependency licenses.
case "$arch" in
    x86_64|aarch64) target="$arch-unknown-linux-gnu" ;;
    armv6) target=arm-unknown-linux-gnueabihf ;;
    *) echo "Unsupported target: $arch" >&2; exit 1 ;;
esac
