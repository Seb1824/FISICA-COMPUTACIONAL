"""Schrodinger 1D en unidades atomicas y con extremos de Dirichlet."""
import numpy as np


def gauss(x, centro, sigma, k):
    d = x-centro
    return np.exp(-d*d/(4*sigma*sigma)+1j*k*d)/(2*np.pi*sigma*sigma)**.25


def inicial(x, centro, sigma, k):
    psi = gauss(x, centro, sigma, k)
    psi[[0, -1]] = 0
    return psi/np.sqrt(np.vdot(psi, psi).real*(x[1]-x[0]))


class CrankNicolson:
    def __init__(self, potencial, dx, dt):
        self.alpha = 1j*dt/(4*dx**2)
        gamma = .5j*dt*potencial[1:-1]
        diag = 1+2*self.alpha+gamma
        self.diag_b = diag.conj()
        self.sup = np.zeros_like(diag)
        self.inv_pivote = np.empty_like(diag)
        lado = -self.alpha
        # Eliminacion de Thomas, reutilizada mientras dt y V sean fijos.
        self.inv_pivote[0] = 1/diag[0]
        self.sup[0] = lado*self.inv_pivote[0]
        for j in range(1, len(diag)):
            self.inv_pivote[j] = 1/(diag[j]-lado*self.sup[j-1])
            self.sup[j] = lado*self.inv_pivote[j]

    def paso(self, psi):
        a = self.alpha
        d = self.diag_b*psi[1:-1]+a*(psi[:-2]+psi[2:])
        d[0] *= self.inv_pivote[0]
        for j in range(1, len(d)):
            d[j] = (d[j]+a*d[j-1])*self.inv_pivote[j]
        for j in range(len(d)-2, -1, -1):
            d[j] -= self.sup[j]*d[j+1]
        return np.pad(d, 1)


def euler(psi, potencial, dx, dt):
    h_psi = (-(psi[:-2]-2*psi[1:-1]+psi[2:])/(2*dx**2)
             + potencial[1:-1]*psi[1:-1])
    return np.pad(psi[1:-1]-1j*dt*h_psi, 1)


def momentos(x, psi):
    dx = x[1]-x[0]
    peso = abs(psi)**2
    suma = peso.sum()
    centro = np.dot(peso, x)/suma
    sigma = np.sqrt(np.dot(peso, (x-centro)**2)/suma)
    return dx*suma, centro, sigma


def dispersion_p(psi, dx):
    suma = np.vdot(psi, psi).real
    derivada = (psi[2:]-psi[:-2])/(2*dx)
    media = np.vdot(psi[1:-1], -1j*derivada).real/suma
    diferencias = np.diff(psi)/dx
    segundo = np.vdot(diferencias, diferencias).real/suma
    return np.sqrt(max(0., segundo-media**2))
