"""Inverse transforms; Gamma uses numerical inversion via scipy.special."""
import math
from scipy.special import ndtri, gammaincinv

def _check(u):
    if not 0 < u < 1: raise ValueError('u must be in (0,1)')

def lognormal(u, mu, sigma):
    _check(u); return math.exp(mu+sigma*ndtri(u))

def gamma(u, shape, scale):
    _check(u); return float(scale*gammaincinv(shape,u))

def empirical(u, sorted_values):
    _check(u)
    if len(sorted_values)==0: raise ValueError('Empty sample')
    return float(sorted_values[math.ceil(len(sorted_values)*u)-1])

def triangular(u, low, mode, high):
    _check(u)
    if not low <= mode <= high or low==high: raise ValueError('Invalid bounds')
    if u < (mode-low)/(high-low):
        return low+math.sqrt(u*(high-low)*(mode-low))
    return high-math.sqrt((1-u)*(high-low)*(high-mode))

def bernoulli(u, p):
    _check(u)
    if not 0 <= p <= 1: raise ValueError('Invalid probability')
    return int(u<p)
