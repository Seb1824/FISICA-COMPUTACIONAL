"""Estados coherente y comprimido; comparacion Crank-Nicolson y Euler."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from practica9_cn import CrankNicolson, dispersion_p, euler, inicial, momentos

OUT = Path(__file__).resolve().parent
X = np.linspace(-12., 12., 512)
DX = X[1]-X[0]
V = X*X/2
DT = .005


def simular(fin, centro, sigma, comparar_euler=False):
    t = np.r_[np.arange(int(fin/DT)+1)*DT, fin]
    psi = inicial(X, centro, sigma, 0.)
    psi_e = psi.copy()
    cn = CrankNicolson(V, DX, DT)
    log_escala = 0.
    datos, datos_e = [], []
    for j, tiempo in enumerate(t):
        if j > 0:
            dt = DT if j < len(t)-1 else tiempo-t[j-1]
            operador = cn if j < len(t)-1 else CrankNicolson(V, DX, dt)
            psi = operador.paso(psi)
            if comparar_euler:
                psi_e = euler(psi_e, V, DX, dt)
                # Se guarda la escala perdida; no se modifica la norma fisica.
                norma = DX*np.vdot(psi_e, psi_e).real
                log_escala += np.log10(norma)
                psi_e /= np.sqrt(norma)
        datos.append((*momentos(X, psi), dispersion_p(psi, DX)))
        if comparar_euler:
            norma, media, _ = momentos(X, psi_e)
            datos_e.append((log_escala+np.log10(norma), media))
    return t, np.array(datos), np.array(datos_e)


def coherente():
    t, cn, eu = simular(4*np.pi, -4., 1/np.sqrt(2), True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    a.plot(t, np.log10(cn[:, 0]), color='#20599e', label='CN')
    a.plot(t, eu[:, 0], color='#a54631', label='Euler')
    a.set(ylabel=r'$\log_{10}P(t)$')
    b.plot(t, cn[:, 1], color='#20599e', label='CN')
    b.plot(t, eu[:, 1], color='#a54631', label='Euler (centro normalizado)')
    b.plot(t, -4*np.cos(t), '--', color='.25', label='Teoría')
    b.set(ylabel=r'$\langle x(t)\rangle$ (u. a.)')
    for ax in (a, b):
        ax.set(xlabel='Tiempo (u. a.)')
        ax.legend(fontsize=8)
        ax.grid(alpha=.23)
    fig.savefig(OUT/'practica9_punto4_coherente.png', dpi=185)
    plt.close(fig)
    return {
        'max_error_norma_CN_coherente': np.max(abs(cn[:, 0]-1)),
        'log10_norma_final_Euler': eu[-1, 0],
        'max_error_centro_CN': np.max(abs(cn[:, 1]+4*np.cos(t))),
        'sigma_CN_coherente_min': cn[:, 2].min(),
        'sigma_CN_coherente_max': cn[:, 2].max(),
    }


def comprimido():
    sigma = .35
    t, cn, _ = simular(2*np.pi, 0., sigma)
    c, s = np.cos(t), np.sin(t)
    sig_x = np.hypot(sigma*c, s/(2*sigma))
    sig_p = np.hypot(c/(2*sigma), sigma*s)
    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout='constrained')
    ax.plot(t, cn[:, 2], color='#20599e', label=r'$\sigma_x$ CN')
    ax.plot(t, cn[:, 3], color='#a54631', label=r'$\sigma_p$ CN')
    ax.plot(t, sig_x, '--', color='#183d68', lw=.9, label=r'$\sigma_x$ exacta')
    ax.plot(t, sig_p, '--', color='#753322', lw=.9, label=r'$\sigma_p$ exacta')
    ax.set(xlabel='Tiempo (u. a.)', ylabel='Dispersión en u. a.')
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=.23)
    fig.savefig(OUT/'practica9_punto4_comprimido.png', dpi=185)
    plt.close(fig)
    return {
        'sigma_x_min': cn[:, 2].min(), 'sigma_x_max': cn[:, 2].max(),
        'sigma_p_min': cn[:, 3].min(), 'sigma_p_max': cn[:, 3].max(),
        'producto_min': (cn[:, 2]*cn[:, 3]).min(),
        'max_error_norma_CN_comprimido': np.max(abs(cn[:, 0]-1)),
    }


if __name__ == '__main__':
    resultados = coherente() | comprimido()
    texto = ''.join(f'{k}: {v:.12g}\n' for k, v in resultados.items())
    (OUT/'practica9_punto4_resultados.txt').write_text(texto, encoding='utf-8')
    print(texto)
