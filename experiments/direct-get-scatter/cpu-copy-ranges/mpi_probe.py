"""MPI datatype local pack/unpack only. Never launch multi-rank."""

from mpi4py import MPI

assert MPI.Query_thread() == MPI.THREAD_MULTIPLE
assert MPI.COMM_WORLD.size == 1


def mpi_copy(src, dst, s, d, n):
    if not len(n):
        return
    if s[0] != 0 or (s[1:] != s[:-1] + n[:-1]).any() or s[-1] + n[-1] != len(src):
        raise ValueError("expected contiguous source")
    mpi_stream(src, dst, d, n, True)


def mpi_stream(flat, other, positions, lengths, scatter):
    if not len(flat):
        return
    if (
        (positions < 0).any()
        or (lengths < 0).any()
        or (lengths > len(other) - positions).any()
        or lengths.sum() != len(flat)
    ):
        raise ValueError("invalid input")
    typ = MPI.BYTE.Create_hindexed(lengths, positions)
    try:
        # mpi4py infers the count from the buffer size divided by the extent.
        view = typ.Create_resized(0, len(other))
        try:
            view.Commit()
            if scatter:
                n = view.Unpack(flat, 0, other, MPI.COMM_SELF)
            else:
                n = view.Pack(other, flat, 0, MPI.COMM_SELF)
            if n != len(flat):
                raise ValueError("short copy")
        finally:
            view.Free()
    finally:
        typ.Free()
