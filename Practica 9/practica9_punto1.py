"""Dualidad de de Broglie y comparacion con la difusion browniana."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
HBAR, ME, E = 1.054571817e-34, 9.1093837e-31, 1.602176634e-19


def longitud(voltaje):
    return 2*np.pi*HBAR/np.sqrt(2*ME*E*voltaje)


def anchura(t, sigma):
    return sigma*np.hypot(1, HBAR*t/(2*ME*sigma**2))


def main():
    energia = E*150
    p = np.sqrt(2*ME*energia)
    sigma = 1e-9
    td = np.sqrt(3)*2*ME*sigma**2/HBAR
    pendiente = HBAR/(2*ME*sigma)
    # D ilustrativo: ambas varianzas coinciden en el td del paquete de 1 nm.
    d = 3*sigma**2/(2*td)
    resultados = {
        'K_J': energia, 'p_kg_m_s': p, 'lambda_A': longitud(150)*1e10,
        'k_m_inverso': p/HBAR, 'v_f_m_s': p/(2*ME), 'v_g_m_s': p/ME,
        'sigma_p': HBAR/(2*sigma), 'sigma_k_m_inverso': 1/(2*sigma),
        'td_fs': td*1e15, 'td_mitad_fs': td*1e15/4,
        'pendiente_nm_fs': pendiente*1e-6,
        'coef_varianza_nm2_fs2': (pendiente*1e-6)**2,
        'D_browniano_m2_s': d,
    }
    texto = ''.join(f'{k}: {v:.12g}\n' for k, v in resultados.items())
    (OUT/'practica9_punto1_resultados.txt').write_text(texto, encoding='utf-8')
    print(texto)
    graficar(sigma, td, d)


def graficar(sigma, td, d):
    t = np.linspace(0, 60, 501)*1e-15
    tl = np.geomspace(.3, 60, 400)*1e-15
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.8, 3.7), layout='constrained')
    for s, color in ((sigma, '#20599e'), (sigma/2, '#a54631')):
        etiqueta = fr'Cuántico, $\sigma_0={s*1e9:g}$ nm'
        a.plot(t*1e15, anchura(t, s)*1e9, color=color, label=etiqueta)
        exceso = (HBAR*tl/(2*ME*s))**2
        b.loglog(tl*1e15, exceso*1e18, color=color, label=etiqueta)
    a.plot(t*1e15, np.sqrt(sigma**2+2*d*t)*1e9,
           '--', color='.32', label='Browniano, 1 nm')
    a.scatter(td*1e15, 2*sigma*1e9, color='.32', s=15, zorder=4)
    b.loglog(tl*1e15, 2*d*tl*1e18, '--', color='.32', label='Browniano')
    a.set(ylabel=r'Anchura $\sigma(t)$ (nm)')
    b.set(ylabel=r'Exceso de varianza $\sigma^2(t)-\sigma_0^2$ (nm$^2$)')
    for ax in (a, b):
        ax.set(xlabel='Tiempo (fs)')
        ax.grid(alpha=.23)
        ax.legend(fontsize=7.7)
    fig.savefig(OUT/'practica9_punto1_dualidad.png', dpi=185)
    plt.close(fig)


if __name__ == '__main__':
    main()
