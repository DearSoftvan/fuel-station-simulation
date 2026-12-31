import unittest
from scipy import stats
from random_generator.lcg import LCG
from distributions.inverse_transform import lognormal,gamma,empirical,triangular,bernoulli

class StochasticTests(unittest.TestCase):
    def test_lcg(self):
        a=LCG(42); self.assertAlmostEqual(a.random(),(1083814273+.5)/2**32); self.assertEqual(a.state,1083814273)
        b=LCG(42); c=LCG(42); self.assertEqual([b.random() for _ in range(100)],[c.random() for _ in range(100)])
    def test_inverse(self):
        for u in [.01,.25,.5,.95,.99]:
            self.assertAlmostEqual(stats.lognorm.cdf(lognormal(u,2,.8),.8,scale=__import__('math').exp(2)),u)
            self.assertAlmostEqual(stats.gamma.cdf(gamma(u,4,18),4,scale=18),u)
            self.assertAlmostEqual(stats.triang.cdf(triangular(u,5,10,20),1/3,loc=5,scale=15),u)
    def test_empirical(self):
        self.assertEqual(empirical(.25,[10,20,30,40]),10)
        self.assertEqual(empirical(.25001,[10,20,30,40]),20)
        self.assertEqual(empirical(.9999,[10,20,30,40]),40)
    def test_bernoulli(self):
        self.assertEqual(bernoulli(.1,.2),1); self.assertEqual(bernoulli(.2,.2),0)
    def test_endpoints(self):
        for u in [0,1]:
            with self.assertRaises(ValueError): gamma(u,4,18)

if __name__=='__main__': unittest.main()
