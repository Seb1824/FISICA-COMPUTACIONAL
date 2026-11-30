"""Transformacion de velocidades y supervivencia de muones."""
from pathlib import Path
from math import exp, sqrt
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
C = 299_792_458.0


def main():
    beta_a, beta_b = 0.8, -0.8
    beta_gal = beta_b-beta_a
    beta_lor = beta_gal/(1-beta_a*beta_b)
    altura, beta, vida = 10_000.0, 0.995, 2.20e-6
    dt = altura/(beta*C)
    gamma = 1/sqrt(1-beta**2)
    dtau = dt/gamma
    resultados = (
        ('velocidad_Galileo_sobre_c', beta_gal),
        ('velocidad_Lorentz_sobre_c', beta_lor),
        ('velocidad_Galileo_m_s', beta_gal*C),
        ('velocidad_Lorentz_m_s', beta_lor*C),
        ('tiempo_Tierra_us', dt*1e6),
        ('gamma', gamma),
        ('tiempo_propio_us', dtau*1e6),
        ('fraccion_relativista', exp(-dtau/vida)),
        ('fraccion_clasica', exp(-dt/vida)),
    )
    texto = ''.join(f'{nombre}: {valor:.12g}\n' for nombre, valor in resultados)
    for b in (.10, .50, .90, .995):
        texto += f'gamma({b:g} c): {1/sqrt(1-b*b):.12g}\n'
    (OUT/'lab8_punto1_resultados.txt').write_text(texto, encoding='utf-8')
    print(texto)
    graficar(altura, beta, vida, gamma)


def graficar(altura, beta_muon, vida, gamma):
    beta = np.linspace(0, .99, 400)
    h = np.linspace(0, altura, 401)
    vuelo = (altura-h)/(beta_muon*C)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.65), layout='constrained')
    a.plot(beta, 2*beta, '--', color='#ac452e', label='Galileo')
    a.plot(beta, 2*beta/(1+beta**2), color='#205b9e', label='Lorentz')
    a.axhline(1, ls=':', color='.4', label='Límite causal')
    a.set(xlabel=r'Rapidez de cada nave $\beta$', ylabel=r"$|u'_B|/c$")
    b.semilogy(h/1000, np.exp(-vuelo/vida), '--', color='#ac452e',
               label='Galileo')
    b.semilogy(h/1000, np.exp(-vuelo/(gamma*vida)), color='#205b9e',
               label='Lorentz')
    b.set(xlabel='Altitud (km)', ylabel=r'$N(h)/N_0$')
    for ax in (a, b):
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(OUT/'lab8_punto1_cinematica.png', dpi=185)
    plt.close(fig)


if __name__ == '__main__':
    main()
