from numba import njit


@njit(cache=True, nogil=True)
def numba_loop(src, dst, src_pos, dst_pos, lengths):
    if len(src_pos) != len(lengths) or len(dst_pos) != len(lengths):
        raise ValueError("inconsistent ranges")
    for i in range(len(lengths)):
        s, d, n = src_pos[i], dst_pos[i], lengths[i]
        if s < 0 or d < 0 or n < 0 or n > len(src) - s or n > len(dst) - d:
            raise ValueError("invalid byte range")
        for j in range(n):
            dst[d + j] = src[s + j]
