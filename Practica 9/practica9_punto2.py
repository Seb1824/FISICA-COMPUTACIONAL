"""Paquete libre, solucion compleja exacta y convergencia acoplada."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from practica9_cn import CrankNicolson, inicial, momentos

OUT = Path(__file__).resolve().parent
X0, SIGMA, K0 = -8., 1.2, 3.


def exacta(x, t):
    q = 1+1j*t/(2*SIGMA**2)
    d = x-X0
    fase = K0*d-K0**2*t/2
    envolvente = -(d-K0*t)**2/(4*SIGMA**2*q)
    return np.exp(envolvente+1j*fase)/((2*np.pi*SIGMA**2)**.25*np.sqrt(q))


def simular(n, dt):
    x = np.linspace(-20., 20., n)
    dx = x[1]-x[0]
    t = np.arange(round(4/dt)+1)*dt
    psi = inicial(x, X0, SIGMA, K0)
    cn = CrankNicolson(np.zeros_like(x), dx, dt)
    diag = [momentos(x, psi)]
    for _ in t[1:]:
        psi = cn.paso(psi)
        diag.append(momentos(x, psi))
    return x, t, psi, np.array(diag)


def main():
    filas = []
    for n, dt in ((256, .04), (512, .02), (1024, .01)):
        x, t, psi, diag = simular(n, dt)
        dx = x[1]-x[0]
        error = np.sqrt(dx*np.sum(abs(psi-exacta(x, 4))**2))
        filas.append([n, dx, dt, error, np.max(abs(diag[:, 0]-1))])
        if n == 512:
            dibujar(x, t, psi, diag)
    with (OUT/'practica9_punto2_convergencia.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['nodos', 'dx', 'dt', 'error_L2', 'max_error_norma', 'razon'])
        for j, fila in enumerate(filas):
            razon = None if j == 0 else filas[j-1][3]/fila[3]
            w.writerow([*fila, razon])
            print(*fila, razon)


def dibujar(x, t, psi, diag):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
    for tiempo, estado, color in (
        (0., inicial(x, X0, SIGMA, K0), '#20599e'), (4., psi, '#a54631')
    ):
        a.plot(x, abs(estado)**2, color=color, label=f'CN, t={tiempo:g}')
        a.plot(x, abs(exacta(x, tiempo))**2, '--', color=color,
               label=f'Teórica, t={tiempo:g}')
    a.set(xlabel='Posición (u. a.)', ylabel=r'$|\psi|^2$', xlim=(-15, 12))
    b.plot(t, diag[:, 2], color='#20599e', label='CN')
    b.plot(t, SIGMA*np.hypot(1, t/(2*SIGMA**2)), '--', color='#a54631',
           label='Teórica')
    b.set(xlabel='Tiempo (u. a.)', ylabel=r'Anchura $\sigma_x$ (u. a.)')
    for ax in (a, b):
        ax.grid(alpha=.23)
        ax.legend(fontsize=8)
    print('N=512: anchuras finales CN y exacta:', diag[-1, 2],
          SIGMA*np.hypot(1, 4/(2*SIGMA**2)))
    fig.savefig(OUT/'practica9_punto2_libre.png', dpi=185)
    plt.close(fig)


if __name__ == '__main__':
    main()
