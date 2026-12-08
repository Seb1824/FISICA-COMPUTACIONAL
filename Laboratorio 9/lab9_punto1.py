"""Longitud de onda de electrones y dispersion de paquetes libres."""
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
    resultados = {
        'K_J': energia, 'p_kg_m_s': p, 'lambda_A': longitud(150)*1e10,
        'k_m_inverso': p/HBAR, 'v_f_m_s': p/(2*ME), 'v_g_m_s': p/ME,
        'sigma_p': HBAR/(2*sigma), 'sigma_k_m_inverso': 1/(2*sigma),
        'td_fs': np.sqrt(3)*2*ME*sigma**2/HBAR*1e15,
        'td_mitad_fs': np.sqrt(3)*2*ME*(sigma/2)**2/HBAR*1e15,
        'pendiente_nm_fs': HBAR/(2*ME*sigma)*1e-6,
    }
    texto = ''.join(f'{k}: {v:.12g}\n' for k, v in resultados.items())
    (OUT/'lab9_punto1_resultados.txt').write_text(texto, encoding='utf-8')
    print(texto)
    v = np.linspace(50, 500, 500)
    t = np.linspace(0, 60, 500)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.7, 3.6), layout='constrained')
    a.plot(v, longitud(v)*1e10, color='#20599e')
    a.scatter([150], [longitud(150)*1e10], color='#a54631', zorder=3)
    a.set(xlabel='Voltaje (V)', ylabel=r'$\lambda$ (Å)')
    for s, color in ((1e-9, '#20599e'), (.5e-9, '#a54631')):
        b.plot(t, anchura(t*1e-15, s)*1e9, color=color,
               label=fr'$\sigma_0={s*1e9:g}$ nm')
    b.set(xlabel='Tiempo (fs)', ylabel=r'$\sigma(t)$ (nm)')
    b.legend()
    for ax in (a, b):
        ax.grid(alpha=.23)
    fig.savefig(OUT/'lab9_punto1_dualidad.png', dpi=185)
    plt.close(fig)


if __name__ == '__main__':
    main()
