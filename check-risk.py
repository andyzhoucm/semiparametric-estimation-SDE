"""Reproduce the phase integrals and check both risk identities. Run with Python and NumPy."""
import numpy as np

def phase_risks(n):
    a = (np.arange(n)+.5)*(2*np.pi/n)
    offset = 2*np.cos(a)[:,None]
    avg = offset - 2/np.pi*np.sin(a)[None,:]
    var = .5 - (2/np.pi*np.sin(a)[None,:])**2
    # The independent risk integrates over four random phases.
    def loss(z):
        return (z/(80+z))**2
    for b in [2,4,10,20,np.inf]:
        q = 2/np.pi*np.cos(a)[None,:]*np.tan(np.pi/(2*b))
        same, own = var + 3*q*q, var - q*q
        risk = 0.
        for x in offset.ravel():
            m = x - 2/np.pi*np.sin(a)
            risk += np.mean(loss(var[:,:,None]+(avg[:,:,None]-m)**2+
                                q.ravel()**2+2*q[:,:,None]*q.ravel()))/n
        print(n,b,*np.sqrt([loss(own).mean(),loss(same).mean(),risk]))

def check():
    rng = np.random.default_rng(17)
    for _ in range(20):
        x,y = rng.standard_normal((2,35,4))
        d,e = rng.standard_normal((2,35))
        a,b = np.linalg.pinv(x),np.linalg.pinv(y)
        r = np.block([[np.eye(35),-x@b],[-y@a,np.eye(35)]])
        z = r@np.r_[d,e]
        direct = np.sum((r.T@z)**2)/(z@z)**2
        h,k = x.T@x,y.T@y
        v = a@d-b@e
        s = np.sum((d-x@a@d)**2+(e-y@b@e)**2)
        c = (h+k)@v
        formula = (s+c@(np.linalg.inv(h)+np.linalg.inv(k))@c)/(s+v@c)**2
        np.testing.assert_allclose(direct,formula,rtol=1e-12)
    t = (np.arange(20000)+.5)/20000
    for b in [2,4,10,20]:
        q = np.mean((-1.)**np.floor(t*b)*np.cos(np.pi*t+.4))
        np.testing.assert_allclose(q,2/np.pi*np.cos(.4)*np.tan(np.pi/(2*b)),rtol=1e-8)
    print("Matrix and block integral checks passed.")

if __name__ == "__main__":
    check()
    for n in (24,48):
        phase_risks(n)
