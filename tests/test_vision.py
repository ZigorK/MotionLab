from motionlab.vision import *


def boards():
    a = np.full((400, 520, 3), 255, np.uint8)
    for y in range(7):
        for x in range(10):
            if (x + y) % 2 == 0:
                a[60 + 40 * y : 100 + 40 * y, 60 + 40 * x : 100 + 40 * x] = 0
    k = np.array([[700.0, 0, 320], [0, 700, 240], [0, 0, 1]])
    for i in range(10):
        xyz = np.array(
            [[-0.05, -0.05, 0], [0.21, -0.05, 0], [0.21, 0.15, 0], [-0.05, 0.15, 0]]
        )
        pts = cv.projectPoints(
            xyz,
            np.array([0.3 * np.sin(i), 0.3 * np.cos(i), 0.04 * i]),
            np.array([-0.08, -0.05, 0.4 + 0.01 * i]),
            k,
            None,
        )[0]
        h = cv.getPerspectiveTransform(
            np.float32([[0, 0], [520, 0], [520, 400], [0, 400]]), pts.astype(np.float32)
        )
        yield cv.warpPerspective(a, h, (640, 480), borderValue=(255, 255, 255))


def test_board(tmp_path):
    p = tmp_path / "k.json"
    assert calibrate(boards(), p, "render") < 0.7
    d = json.loads(p.read_text())
    k = np.array(d["K"])
    assert abs(k[0, 0] - 700) < 25
    im = next(boards())
    dist = np.array(d["D"])
    r, t = extrinsics(im, k, dist)
    np.testing.assert_allclose(
        plane(corners(im), k, dist, r, t), board()[:, :2], atol=0.001
    )
