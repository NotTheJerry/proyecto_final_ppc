import matplotlib.pyplot as plt

hilos = [1, 2, 4, 8, 16, 32]
tiempos = [24.50, 12.62, 6.53, 3.41, 2.10, 1.95]
speedup = [1.00, 1.94, 3.75, 7.18, 11.66, 12.56]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 1. Gráfica de Tiempos
ax1.plot(hilos, tiempos, marker='o', color='blue', label='Tiempo Medido')
ax1.set_title('Tiempo de Ejecución vs Número de Hilos')
ax1.set_xlabel('Hilos')
ax1.set_ylabel('Tiempo (segundos)')
ax1.grid(True)

# 2. Gráfica de Speedup con Identificaciones de Leyes Físicas
ax2.plot(hilos, speedup, marker='s', color='green', label='Speedup Empírico')
ax2.plot(hilos, hilos, linestyle=':', color='gray', label='Escalamiento Ideal Lineal')

# Límite de Ley de Amdahl
ax2.axhline(y=25.0, color='red', linestyle='--', label='Límite Teórico Absoluto (Amdahl = 25.0x)')

# Punto de Degradación
ax2.annotate('Punto de Degradación por\nOverhead de Oversubscription (>16 hilos)', 
             xy=(32, 12.56), xytext=(12, 6),
             arrowprops=dict(facecolor='orange', shrink=0.08, width=2, headwidth=8))

ax2.set_title('Aceleración (Speedup) vs Número de Hilos')
ax2.set_xlabel('Hilos')
ax2.set_ylabel('Factor de Aceleración (x)')
ax2.set_ylim(0, 35)
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('performance_metrics.png', dpi=300)
print("Gráfica exportada exitosamente como 'performance_metrics.png'")