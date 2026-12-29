# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

scatter = pytest.importorskip("transfer_queue._scatter").scatter


def test_scatter_disjoint_rows_across_windows():
    # Two SUs share a column. Each reply arrives out of order and straddles row and block boundaries.
    stride = 2051  # Leave sentinel bytes around every row, including the longest (2049 B).
    dst = np.full(6 * stride, 255, dtype=np.uint8)
    expected = dst.copy()
    ends = [1023, 2047, 4096]
    with ThreadPoolExecutor(max_workers=2) as workers:
        calls = []
        for i in range(2):
            src = np.frombuffer(bytes((j + i) % 251 for j in range(4096)), dtype=np.uint8)
            offsets = [1 + (row + i) * stride for row in (4, 0, 2)]
            for start, end, offset in zip([0, *ends[:-1]], ends, offsets, strict=True):
                expected[offset : offset + end - start] = src[start:end]
            for start, end in [(31, 2060), (0, 31), (2060, 4096)]:
                calls.append(workers.submit(scatter, src[start:end], dst, ends, offsets, start))
        for call in calls:
            call.result()
    np.testing.assert_array_equal(dst, expected)


def test_scatter_validates_before_writing():
    src = np.arange(8, dtype=np.uint8)
    dst = np.full(8, 255, dtype=np.uint8)
    for ends, offsets, start in [
        ([4, 8], [0], 0),
        ([4, 3, 8], [0, 4, 5], 0),
        ([4, 8], [0, 5], 0),
        ([4, 8], [0, 4], 1),
        ([4, 8], [0, 4], 2**64 - 1),
    ]:
        with pytest.raises(ValueError):
            scatter(src, dst, ends, offsets, start)
    with pytest.raises(ValueError):
        scatter(dst[:4], dst, [4], [1], 0)
    with pytest.raises(ValueError):
        scatter(src[::2], dst, [4], [0], 0)
    dst.flags.writeable = False
    with pytest.raises(ValueError):
        scatter(src, dst, [8], [0], 0)
    assert (dst == 255).all()
