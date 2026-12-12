import numpy as np
from scipy import integrate, stats
rng=np.random.default_rng(5); n=4_000_000
b=rng.standard_normal(n)*rng.standard_normal(n); q=stats.norm.ppf((np.arange(n)+.5)/n)
print("rho_NS(w v1) =",(np.mean(np.sort(b)*q))**2/np.mean(b*b))
x=rng.standard_normal(n); b=x**3-3*x
print("rho_NS(He3) =",(np.mean(np.sort(b)*q))**2/np.mean(b*b))
v,_=integrate.quad(lambda t:abs(3*t*t-6*t)*np.exp(-t),0,60,points=[2]); print("He3 radial-twist supremum =",(v/2)**2/6)
# step rotation T(v,w): rotate v by sign(w): b = w v1 -> |w| v1
w=rng.standard_normal(n); v1=rng.standard_normal(n); print("step rotation rho =",np.mean(v1*(abs(w)*v1))**2, "2/pi",2/np.pi)
z=rng.standard_normal((n,2)); r2=(z**2).sum(1)/2
for k in (.5,1,2,4):
    # b(T(z)) = first coordinate of z rotated by kappa r^2/2
    f=z[:,0]*np.cos(k*r2)-z[:,1]*np.sin(k*r2); g=np.array([np.mean(z[:,0]*f),np.mean(z[:,1]*f)]); c=(1+1j*k)**-2
    print(k,"g",g.round(4),"(1+ik)^-2",np.round([c.real,c.imag],4),"rho",round(float(g@g),4))
