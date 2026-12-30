import math
import unittest

import numpy as np
import numpy.testing as npt

import sigpy.mri.rf as rf

if __name__ == "__main__":
    unittest.main()


class TestTrajGrad(unittest.TestCase):
    def test_min_gradient(self):
        t = np.linspace(0, 1, 1000)
        kx = np.sin(2.0 * math.pi * t)
        ky = np.cos(2.0 * math.pi * t)
        kz = t
        k = np.stack((kx, ky, kz), axis=-1)

        (g, k, s, t) = rf.min_time_gradient(
            k, 0.0, 0.0, gmax=4, smax=15, dt=4e-3, gamma=4.257
        )

        npt.assert_almost_equal(np.max(t), 0.916, decimal=4)

    def test_trap_grad(self):
        dt = 4e-6  # s
        area = 200 * dt
        dgdt = 18000  # g/cm/s
        gmax = 2  # g/cm

        trap, _ = rf.trap_grad(area, gmax, dgdt, dt)

        npt.assert_almost_equal(area, np.sum(trap) * dt, decimal=3)
        npt.assert_almost_equal(gmax, np.max(trap), decimal=1)

    def test_min_trap_grad(self):
        dt = 4e-6  # s
        area = 200 * dt
        dgdt = 18000  # g/cm/s
        gmax = 2  # g/cm

        trap, _ = rf.min_trap_grad(area, gmax, dgdt, dt)

        npt.assert_almost_equal(area, np.sum(trap) * dt, decimal=3)
        npt.assert_almost_equal(gmax, np.max(trap), decimal=1)

    def test_spiral_varden_rewinder(self):
        gts = 4e-6  # s
        gslew = 150
        gamp = 4  # g/cm

        # the spirals end in different quadrants of k-space
        quadrants = set()
        for fov in [20, 21, 22, 23, 24, 25]:
            args = (fov, 0.5, gts, gslew, gamp, 75, 75, 4)
            g_ref, k_ref, _, _, dens_ref = rf.spiral_varden(*args)
            g, k, _, _, dens = rf.spiral_varden(*args, rewinder=True)

            quadrants.add(tuple(np.sign(k_ref[-1])))
            n = len(g_ref)
            npt.assert_array_equal(g[:n], g_ref)
            npt.assert_allclose(k[-1], 0, atol=1e-6 * np.max(np.abs(k_ref)))
            npt.assert_array_less(np.abs(g[n:]), gamp * 1.001)
            self.assertEqual(len(dens) - len(dens_ref), len(g) - n)

        self.assertEqual(len(quadrants), 4)
