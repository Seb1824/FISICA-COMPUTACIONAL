"""Dispersion de un paquete por una barrera rectangular."""
from math import erfc, sqrt
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from practica9_cn import CrankNicolson, inicial

OUT = Path(__file__).resolve().parent
SIGMA, K0, V0, ANCHO = 1.2, 3., 5., 1.


def transmision_plana(k):
    energia = k*k/2
    qd = np.sqrt(2*abs(energia-V0))*ANCHO
    f = np.sinc(qd/np.pi)
    debajo = energia < V0
    f[debajo] = np.sinh(qd[debajo])/qd[debajo]
    return 1/(1+V0**2*ANCHO**2*f*f/(2*energia))


def main():
    x = np.linspace(-20., 20., 1024)
    dx, dt = x[1]-x[0], .01
    izquierda, derecha = x < 0, x > ANCHO
    barrera = ~(izquierda | derecha)
    v = V0*barrera
    psi = inicial(x, -8., SIGMA, K0)
    cn = CrankNicolson(v, dx, dt)
    instantaneas = {0: abs(psi)**2}
    desvio = 0.
    for paso in range(1, 501):
        psi = cn.paso(psi)
        densidad = abs(psi)**2
        desvio = max(desvio, abs(dx*densidad.sum()-1))
        if paso in (270, 500):
            instantaneas[paso] = densidad
    r, t, interior = [dx*densidad[m].sum()
                     for m in (izquierda, derecha, barrera)]

    # Referencia asintotica en linea abierta, separada de T(t=5).
    sigma_k = 1/(2*SIGMA)
    k_umbral = sqrt(2*V0)
    aportes = []
    for ki, kf in ((1e-8, k_umbral), (k_umbral, 8.)):
        k = np.linspace(ki, kf, 6001)
        pk = np.exp(-.5*((k-K0)/sigma_k)**2)/(sqrt(2*np.pi)*sigma_k)
        aportes.append(np.trapezoid(pk*transmision_plana(k), k))
    resultados = {
        'R_t5': r, 'T_t5': t, 'P_barrera_t5': interior, 'R_mas_T': r+t,
        'P_total': r+t+interior, 'max_error_norma': desvio,
        'energia_media': (K0*K0+sigma_k*sigma_k)/2,
        'peso_incidente_sobre_barrera': .5*erfc((k_umbral-K0)/(sqrt(2)*sigma_k)),
        'T_estacionaria_subumbral': aportes[0],
        'T_estacionaria_sobreumbral': aportes[1],
    }
    texto = ''.join(f'{k}: {v:.12g}\n' for k, v in resultados.items())
    (OUT/'practica9_punto3_resultados.txt').write_text(texto, encoding='utf-8')
    print(texto)
    escala = max(p.max() for p in instantaneas.values())
    fig, ejes = plt.subplots(1, 3, figsize=(10.8, 3.4), sharey=True,
                             layout='constrained')
    for ax, (paso, p) in zip(ejes, instantaneas.items()):
        ax.fill_between([0, ANCHO], .95*escala, color='#d3973c', alpha=.25,
                        label='Barrera escalada')
        ax.plot(x, p, color='#20599e')
        ax.set(title=f't = {paso*dt:g}', xlabel='Posición (u. a.)',
               xlim=(-20, 20))
        ax.grid(alpha=.19)
    ejes[0].set(ylabel=r'$|\psi|^2$')
    ejes[1].legend(fontsize=8)
    fig.savefig(OUT/'practica9_punto3_tunel.png', dpi=185)
    plt.close(fig)


if __name__ == '__main__':
    main()
