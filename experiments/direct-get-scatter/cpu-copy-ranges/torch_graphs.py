import torch


def loop(a, b, s, d, n):
    for i in range(len(n)):
        a.narrow(0, d[i], n[i]).copy_(b.narrow(0, s[i], n[i]))


def backend(graph, args):
    print("new graph nodes=", len(list(graph.graph.nodes)))
    return graph.forward


compiled = torch.compile(loop, fullgraph=True, backend=backend)
src = torch.arange(30, dtype=torch.uint8)
dst = torch.full((30,), 255, dtype=torch.uint8)
a = ([11, 3, 29], [0, 8, 20], [2, 4, 1])
for args in [
    a,
    ([12, 4, 29], [1, 7, 18], [2, 3, 1]),
    ([13, 5], [1, 16], [2, 4]),
    [torch.tensor(i) for i in a],
]:
    try:
        dst.fill_(255)
        compiled(dst, src, *args)
        print(dst.tolist())
    except Exception as e:
        print(type(e).__name__, str(e)[:500])
