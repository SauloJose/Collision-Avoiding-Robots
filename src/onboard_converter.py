"""Conversor de bordo: um único método comandando um time com robôs omni E diff.

Cada método planeja em uma só cinemática: ORCA, RVO, VO e AVOCADO devolvem
[frente, lateral] (omni); S-ORCA, NH-ORCA, DWA e as políticas DRL devolvem [v, w] (diff).
Num YAML misto (cenário 1), cada robô da outra cinemática ganha um conversor, que faz o
papel do controlador de baixo nível de um robô real:

    método --[comando na cinemática dele]--> conversor --[comando do robô]--> IR-Sim

O conversor substitui ``robot.kf``, o ponto de extensão do IR-Sim para cinemáticas. Para
o método, o time fica homogêneo (``kinematics``, ``velocity``, ``vel_min`` e ``vel_max``
passam a ser os da cinemática dele), então planejadores, políticas e sensores não precisam
saber que o time é misto. O movimento continua sendo integrado pela cinemática do YAML,
dentro dos limites do YAML.
"""

from __future__ import annotations

from math import copysign, hypot
from typing import Any

import numpy as np
from irsim.lib import KinematicsHandler
from irsim.util.util import WrapToPi

# Distância (m) do eixo do robô diff ao ponto que segue a velocidade pedida. O centro se
# afasta no máximo LOOKAHEAD da trajetória desse ponto, e os planejadores veem o robô
# convertido com o raio aumentado desse valor (``tracking_error``), como no NH-ORCA. Precisa
# ser maior que v_max * dt / 2 (0,075 m no benchmark) para o rumo não oscilar.
LOOKAHEAD = 0.1
# Abaixo desta velocidade (m/s) o comando é tratado como "parado" (mesmo valor do IR-Sim).
MIN_SPEED = 0.02
# w_max (rad/s) de um omni comandado como diff, se o cenário não tiver nenhum robô diff.
DEFAULT_YAW_RATE = 1.5


class OnboardConverter(KinematicsHandler):
    """Base: aceita comandos em outra cinemática e guarda a cinemática real do robô."""

    def __init__(self, robot: Any, command_kinematics: str) -> None:
        super().__init__(command_kinematics, robot.kf.noise, robot.kf.alpha)
        self.drive = robot.kf
        self.drive_min = np.array(robot.vel_min, dtype=np.float64).reshape(-1)
        self.drive_max = np.array(robot.vel_max, dtype=np.float64).reshape(-1)
        # Comandos não nulos convertidos e, destes, os que precisaram ser reduzidos.
        self.conversions = 0
        self.saturated = 0

    @staticmethod
    def _set_command_limits(robot: Any, low: list[float], high: list[float]) -> None:
        """Limites vistos pelo método e pelo espaço de ação do Gymnasium."""
        robot.vel_min = robot.info.vel_min = np.array(low, dtype=np.float64).reshape(2, 1)
        robot.vel_max = robot.info.vel_max = np.array(high, dtype=np.float64).reshape(2, 1)


class OmniCommandedDiff(OnboardConverter):
    """Robô diferencial que aceita [frente, lateral] (métodos holonômicos).

    Ponto controlado: a velocidade pedida é imposta ao ponto LOOKAHEAD à frente do eixo,
    o que dá v = frente e w = lateral / LOOKAHEAD. Se [v, w] passa dos limites do robô, os
    dois são reduzidos na mesma proporção, o que preserva a direção do movimento. Se o
    ponto teria de recuar e o robô não dá ré, o robô gira no lugar.
    """

    def __init__(self, robot: Any) -> None:
        super().__init__(robot, "omni")
        self._executed = np.zeros((2, 1))
        speed = float(self.drive_max[0])
        self._set_command_limits(robot, [-speed, -speed], [speed, speed])

    def to_drive_command(self, forward: float, lateral: float) -> tuple[np.ndarray, bool]:
        """[frente, lateral] -> ([v, w] sempre exequível, precisou reduzir?)."""
        if hypot(forward, lateral) < MIN_SPEED:
            return np.zeros(2), False
        v_min, (v_max, w_max) = self.drive_min[0], self.drive_max
        if forward < 0.0 <= v_min:
            return np.array([0.0, copysign(w_max, lateral)]), True
        command = np.array([forward, lateral / LOOKAHEAD])
        limits = np.array([v_max if forward >= 0.0 else -v_min, w_max])
        excess = max(1.0, float(np.max(np.abs(command) / limits)))
        return command / excess, excess > 1.0 + 1e-6  # tolerância de ponto flutuante

    def step(self, state: np.ndarray, velocity: np.ndarray, step_time: float) -> np.ndarray:
        forward, lateral = float(velocity[0, 0]), float(velocity[1, 0])
        command, reduced = self.to_drive_command(forward, lateral)
        self.conversions += int(hypot(forward, lateral) >= MIN_SPEED)
        self.saturated += int(reduced)
        self._executed = command.reshape(2, 1)
        return self.drive.step(state, self._executed, step_time)

    def velocity_to_xy(self, state: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        """Velocidade executada no mundo (não a pedida), que é a que os outros robôs veem."""
        if not np.any(velocity):  # parado: o IR-Sim zera a velocidade de quem colidiu
            return np.zeros((2, 1))
        return self.drive.velocity_to_xy(state, self._executed)


class DiffCommandedOmni(OnboardConverter):
    """Robô omni que aceita [v, w] (métodos diferenciais e DRL).

    Um omni anda para a frente enquanto gira, então reproduz exatamente o movimento de um
    diferencial. O modelo ``omni`` do IR-Sim não tem guinada: a translação fica com ele e
    o rumo é integrado aqui, com o w_max dos robôs diferenciais do cenário.
    """

    def __init__(self, robot: Any, yaw_rate: float) -> None:
        super().__init__(robot, "diff")
        self._set_command_limits(
            robot,
            [float(self.drive_min[0]), -yaw_rate],
            [float(self.drive_max[0]), yaw_rate],
        )

    def step(self, state: np.ndarray, velocity: np.ndarray, step_time: float) -> np.ndarray:
        v, w = float(velocity[0, 0]), float(velocity[1, 0])
        self.conversions += int(abs(v) >= MIN_SPEED or w != 0.0)
        next_state = self.drive.step(state, np.array([[v], [0.0]]), step_time)
        next_state[2, 0] = WrapToPi(float(state[2, 0]) + w * step_time)
        return next_state


def install_onboard_converters(sim: Any, command_kinematics: str) -> None:
    """Faz todos os robôs de ``sim`` aceitarem comandos em ``command_kinematics``.

    Robôs que já são dessa cinemática não mudam em nada.
    """
    yaw_rates = [float(r.vel_max[1, 0]) for r in sim.robot_list if r.kinematics == "diff"]
    for robot in sim.robot_list:
        if robot.kinematics == command_kinematics:
            continue
        if (robot.kinematics, command_kinematics) == ("diff", "omni"):
            robot.kf = OmniCommandedDiff(robot)
        elif (robot.kinematics, command_kinematics) == ("omni", "diff"):
            robot.kf = DiffCommandedOmni(robot, max(yaw_rates, default=DEFAULT_YAW_RATE))
        else:
            raise ValueError(
                f"Sem conversor de {command_kinematics!r} para robô {robot.kinematics!r}."
            )


def has_converter(robot: Any) -> bool:
    return isinstance(getattr(robot, "kf", None), OnboardConverter)


def tracking_error(robot: Any) -> float:
    """Maior distância (m) entre o centro do robô e a trajetória que o método pediu."""
    return LOOKAHEAD if isinstance(getattr(robot, "kf", None), OmniCommandedDiff) else 0.0


def drive_kinematics(robot: Any) -> str:
    """Cinemática real do robô (a do YAML), com ou sem conversor."""
    return str(robot.kf.drive.name if has_converter(robot) else robot.kinematics).lower()


def conversion_counts(sim: Any) -> tuple[int, int]:
    """(comandos convertidos, comandos que precisaram ser reduzidos) no episódio."""
    converters = [robot.kf for robot in sim.robot_list if has_converter(robot)]
    return sum(c.conversions for c in converters), sum(c.saturated for c in converters)
