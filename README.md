# Robotics Control Lab 4.1 — SO101 (MuJoCo → Gazebo)  
**Materia:** Fundamentación de Robótica — **TE3001B.102**  
**Actividad:** Controller Tuning Investigation (P / PD / PI / PID) with strong perturbations + cross-simulator validation

---

## Equipo

| Nombre | Matrícula |

| Valentina Gonzalez Benedossi | A00839507 |
| Ricardo Gaspar Ochoa | A00838841 |
| Rhett Nieto Ramírez | A01286100 |
| Oscar Carranza Hernández | A00838649 |
| Jesús María Valderrama Pérez | A01831016 |

---

## Objetivo

Este laboratorio convierte el ajuste de controladores en una investigación de ingeniería:

1) Controlar el brazo **SO101** en **MuJoCo** con perturbaciones activas durante todo el experimento.  
2) Analizar cómo las acciones **Proporcional (P)**, **Derivativa (D)** e **Integral (I)** afectan:
   - rapidez (rise time / speed)
   - overshoot
   - oscilaciones y amortiguamiento
   - error estacionario (steady-state error) bajo perturbación
   - saturación / chatter (si aplica)
3) Seleccionar la mejor configuración y **reproducir la trayectoria comandada en Gazebo** sin rediseñar el movimiento, comparando degradación del tracking y sensibilidad al cambio de simulador.

---

## Escenario (trayectoria fija)

Todas las corridas usan la misma trayectoria:

1. mover desde la pose inicial a **cero**
2. **hold**
3. regresar a la pose inicial
4. **hold** otra vez

**Perturbaciones activas todo el tiempo.**  
No se permite “trucos” como cancelación de gravedad, estabilización artificial o gain scheduling, salvo que se justifique y documente explícitamente.

---

## Controladores a estudiar (mínimo 5 combinaciones por familia)

Se evalúan cuatro familias de control:

- **P**  (Ki = 0, Kd = 0)
- **PD** (Ki = 0)
- **PI** (Kd = 0)
- **PID** (Ki y Kd activos)

Una “combinación” significa una asignación completa de ganancias para el brazo.  
Se puede tunear uniforme por joint, por joint individual o con reglas de escalamiento; debe indicarse la filosofía usada.

---

## Requisitos

- Ubuntu (recomendado)
- Python 3.10+ (ideal 3.12)
- Paquetes de render OpenGL/GLFW (para el viewer)
- Dependencias Python:
  - `mujoco`, `numpy`, `scipy`, `pandas`, `matplotlib`, `dash`, `plotly`

> Nota: en este chat, algunos archivos que se compartieron anteriormente pueden expirar. Este README está escrito para pegarse tal cual y no depende de esos archivos.

---

## Instalación (venv)

Desde la carpeta del repo:

```bash
cd lab4

sudo apt update
sudo apt install -y python3 python3-venv python3-pip

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -U pip
python -m pip install mujoco numpy scipy pandas matplotlib dash plotly
