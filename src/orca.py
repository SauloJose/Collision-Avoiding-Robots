"""ORCA (Optimal Reciprocal Collision Avoidance), van den Berg et al., ISRR 2009/2011.

Porte para Python/Numba da biblioteca RVO2 (https://github.com/snape/RVO2), a implementação
oficial dos autores: ``_obstacle_lines`` + ``_agent_line`` são ``Agent::computeNewVelocity`` e
``_program1/2/3`` são ``linearProgram1/2/3``, com os mesmos nomes e a mesma ordem de casos.
``src/test_methods.py`` compara este arquivo com o C++ da RVO2 (que vem dentro do AVOCADO).

Três casos não existem na API da RVO2 e seguem os artigos:

* obstáculo móvel: plano ORCA com responsabilidade 1 (c = 1 em Alonso-Mora et al., 2010);
* círculo estático: o plano de um disco parado, com responsabilidade 1 e restrição dura, como
  os segmentos (artigo, seção 5.4);
* ``hard_lines``: restrições extras que também nunca são relaxadas (usadas pelo NH-ORCA).

Uma restrição (linha) é [ponto_x, ponto_y, direção_x, direção_y]; o lado permitido é o da
esquerda da direção, como na RVO2.

RVO2 Library: Copyright 2008 University of North Carolina at Chapel Hill, Apache License 2.0.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.scene import NO_OBSTACLES, Obstacles, angular_bias, preferred_velocity, rotated

RVO_EPSILON = 1e-5

# Parâmetros dos exemplos oficiais da RVO2 com obstáculos (Blocks.cc e Roadmap.cc).
NEIGHBOR_DIST = 15.0  # m
MAX_NEIGHBORS = 10
TIME_HORIZON = 5.0  # s
TIME_HORIZON_OBST = 5.0  # s
PERTURBATION = 1e-4  # m/s, perturbação de v_pref que desfaz simetrias


# ============================================================================
# Programas lineares (Agent.cc: linearProgram1, linearProgram2, linearProgram3)
# ============================================================================
@njit(cache=True)
def _program1(lines, line_no, radius, opt_x, opt_y, direction_opt, result):
    px, py, dx, dy = lines[line_no]
    dot = px * dx + py * dy
    discriminant = dot * dot + radius * radius - (px * px + py * py)
    if discriminant < 0.0:
        return False

    root = np.sqrt(discriminant)
    t_left, t_right = -dot - root, -dot + root
    for i in range(line_no):
        qx, qy, ex, ey = lines[i]
        denominator = dx * ey - dy * ex
        numerator = ex * (py - qy) - ey * (px - qx)
        if abs(denominator) <= RVO_EPSILON:
            if numerator < 0.0:
                return False
            continue
        t = numerator / denominator
        if denominator >= 0.0:
            t_right = min(t_right, t)
        else:
            t_left = max(t_left, t)
        if t_left > t_right:
            return False

    if direction_opt:
        t = t_right if opt_x * dx + opt_y * dy > 0.0 else t_left
    else:
        t = min(max((opt_x - px) * dx + (opt_y - py) * dy, t_left), t_right)
    result[0], result[1] = px + t * dx, py + t * dy
    return True


@njit(cache=True)
def _program2(lines, count, radius, opt_x, opt_y, direction_opt, result):
    """Devolve a linha em que falhou (``count`` = resolvido)."""
    norm = np.sqrt(opt_x * opt_x + opt_y * opt_y)
    if direction_opt:
        result[0], result[1] = opt_x * radius, opt_y * radius
    elif norm > radius:
        result[0], result[1] = opt_x / norm * radius, opt_y / norm * radius
    else:
        result[0], result[1] = opt_x, opt_y

    for i in range(count):
        px, py, dx, dy = lines[i]
        if dx * (py - result[1]) - dy * (px - result[0]) > 0.0:
            saved_x, saved_y = result[0], result[1]
            if not _program1(lines, i, radius, opt_x, opt_y, direction_opt, result):
                result[0], result[1] = saved_x, saved_y
                return i
    return count


@njit(cache=True)
def _program3(lines, count, num_hard, begin, radius, result):
    """Minimiza a maior violação das linhas de agentes; as ``num_hard`` primeiras não cedem."""
    distance = 0.0
    projected = np.empty_like(lines)
    for i in range(begin, count):
        px, py, dx, dy = lines[i]
        if dx * (py - result[1]) - dy * (px - result[0]) <= distance:
            continue
        projected[:num_hard] = lines[:num_hard]
        size = num_hard
        for j in range(num_hard, i):
            qx, qy, ex, ey = lines[j]
            determinant = dx * ey - dy * ex
            if abs(determinant) <= RVO_EPSILON:
                if dx * ex + dy * ey > 0.0:
                    continue
                ox, oy = 0.5 * (px + qx), 0.5 * (py + qy)
            else:
                s = (ex * (py - qy) - ey * (px - qx)) / determinant
                ox, oy = px + s * dx, py + s * dy
            gx, gy = ex - dx, ey - dy
            norm = np.sqrt(gx * gx + gy * gy)
            projected[size, 0], projected[size, 1] = ox, oy
            projected[size, 2], projected[size, 3] = gx / norm, gy / norm
            size += 1

        saved_x, saved_y = result[0], result[1]
        if _program2(projected, size, radius, -dy, dx, True, result) < size:
            result[0], result[1] = saved_x, saved_y
        distance = dx * (py - result[1]) - dy * (px - result[0])


@njit(cache=True)
def solve(lines, num_hard, max_speed, pref_velocity, result):
    """Velocidade mais próxima de ``pref_velocity``; devolve False se precisou relaxar."""
    count = lines.shape[0]
    fail = _program2(lines, count, max_speed, pref_velocity[0], pref_velocity[1], False, result)
    if fail == count:
        return True
    if fail < num_hard:
        # Parar sempre respeita as restrições duras (artigo, seção 5.4). Quando é a única
        # saída, o arredondamento faz o programa 2-D parecer inviável: parte-se dela.
        result[0], result[1] = 0.0, 0.0
        fail = num_hard
    _program3(lines, count, num_hard, fail, max_speed, result)
    return False


# ============================================================================
# Restrições (Agent.cc: computeNewVelocity)
# ============================================================================
@njit(cache=True)
def _agent_line(rel_x, rel_y, vx, vy, wx_other, wy_other, combined, tau, share, dt, line):
    """Plano ORCA de um disco em ``rel`` com velocidade ``w``; ``share`` = responsabilidade."""
    rvx, rvy = vx - wx_other, vy - wy_other
    dist_sq = rel_x * rel_x + rel_y * rel_y
    combined_sq = combined * combined

    if dist_sq > combined_sq:
        wx, wy = rvx - rel_x / tau, rvy - rel_y / tau
        w_sq = wx * wx + wy * wy
        dot = wx * rel_x + wy * rel_y
        if dot < 0.0 and dot * dot > combined_sq * w_sq:  # círculo de corte
            w = np.sqrt(w_sq)
            nx, ny = wx / w, wy / w
            dx, dy = ny, -nx
            length = combined / tau - w
            ux, uy = length * nx, length * ny
        else:  # pernas do cone
            leg = np.sqrt(dist_sq - combined_sq)
            if rel_x * wy - rel_y * wx > 0.0:
                dx = (rel_x * leg - rel_y * combined) / dist_sq
                dy = (rel_x * combined + rel_y * leg) / dist_sq
            else:
                dx = -(rel_x * leg + rel_y * combined) / dist_sq
                dy = -(-rel_x * combined + rel_y * leg) / dist_sq
            dot = rvx * dx + rvy * dy
            ux, uy = dot * dx - rvx, dot * dy - rvy
    else:  # já em colisão: sair dela em um passo
        wx, wy = rvx - rel_x / dt, rvy - rel_y / dt
        w = np.sqrt(wx * wx + wy * wy)
        if w < 1e-12:
            nx, ny = 1.0, 0.0
        else:
            nx, ny = wx / w, wy / w
        dx, dy = ny, -nx
        length = combined / dt - w
        ux, uy = length * nx, length * ny

    line[0], line[1] = vx + share * ux, vy + share * uy
    line[2], line[3] = dx, dy


@njit(cache=True)
def _obstacle_lines(
    pos, vel, radius, max_speed, tau, points, directions, nexts, prevs, convex, lines
):
    """Restrições das arestas de polígonos. Preenche ``lines`` e devolve quantas são."""
    reach_sq = (tau * max_speed + radius) ** 2
    radius_sq = radius * radius
    inv = 1.0 / tau
    total = points.shape[0]

    # KdTree: só arestas com o robô do lado de fora, da mais próxima para a mais distante.
    order = np.empty(total, dtype=np.int64)
    dist_sq = np.empty(total)
    found = 0
    for e in range(total):
        ax, ay = points[e]
        bx, by = points[nexts[e]]
        ex, ey = bx - ax, by - ay
        left = (ax - pos[0]) * ey - (ay - pos[1]) * ex
        if left >= 0.0:
            continue
        r = ((pos[0] - ax) * ex + (pos[1] - ay) * ey) / (ex * ex + ey * ey)
        r = min(max(r, 0.0), 1.0)
        qx, qy = ax + r * ex - pos[0], ay + r * ey - pos[1]
        d = qx * qx + qy * qy
        if d >= reach_sq:
            continue
        k = found
        while k > 0 and d < dist_sq[k - 1]:
            dist_sq[k], order[k] = dist_sq[k - 1], order[k - 1]
            k -= 1
        dist_sq[k], order[k] = d, e
        found += 1

    count = 0
    for k in range(found):
        o1 = order[k]
        o2 = nexts[o1]
        r1x, r1y = points[o1, 0] - pos[0], points[o1, 1] - pos[1]
        r2x, r2y = points[o2, 0] - pos[0], points[o2, 1] - pos[1]

        covered = False
        for j in range(count):
            px, py, dx, dy = lines[j]
            side1 = (inv * r1x - px) * dy - (inv * r1y - py) * dx - inv * radius
            side2 = (inv * r2x - px) * dy - (inv * r2y - py) * dx - inv * radius
            if side1 >= -RVO_EPSILON and side2 >= -RVO_EPSILON:
                covered = True
                break
        if covered:
            continue

        dist1, dist2 = r1x * r1x + r1y * r1y, r2x * r2x + r2y * r2y
        ex, ey = points[o2, 0] - points[o1, 0], points[o2, 1] - points[o1, 1]
        s = (-r1x * ex - r1y * ey) / (ex * ex + ey * ey)
        fx, fy = -r1x - s * ex, -r1y - s * ey
        dist_line = fx * fx + fy * fy

        if s < 0.0 and dist1 <= radius_sq:  # em contato com o vértice esquerdo
            if convex[o1]:
                norm = np.sqrt(dist1)
                lines[count, 0], lines[count, 1] = 0.0, 0.0
                lines[count, 2], lines[count, 3] = -r1y / norm, r1x / norm
                count += 1
            continue
        if s > 1.0 and dist2 <= radius_sq:  # em contato com o vértice direito
            if convex[o2] and r2x * directions[o2, 1] - r2y * directions[o2, 0] >= 0.0:
                norm = np.sqrt(dist2)
                lines[count, 0], lines[count, 1] = 0.0, 0.0
                lines[count, 2], lines[count, 3] = -r2y / norm, r2x / norm
                count += 1
            continue
        if 0.0 <= s <= 1.0 and dist_line <= radius_sq:  # em contato com a aresta
            lines[count, 0], lines[count, 1] = 0.0, 0.0
            lines[count, 2], lines[count, 3] = -directions[o1, 0], -directions[o1, 1]
            count += 1
            continue

        # Pernas do cone (um único vértice define o cone quando visto obliquamente).
        if s < 0.0 and dist_line <= radius_sq:
            if not convex[o1]:
                continue
            o2 = o1
            leg = np.sqrt(dist1 - radius_sq)
            lx, ly = (r1x * leg - r1y * radius) / dist1, (r1x * radius + r1y * leg) / dist1
            rx, ry = (r1x * leg + r1y * radius) / dist1, (-r1x * radius + r1y * leg) / dist1
        elif s > 1.0 and dist_line <= radius_sq:
            if not convex[o2]:
                continue
            o1 = o2
            leg = np.sqrt(dist2 - radius_sq)
            lx, ly = (r2x * leg - r2y * radius) / dist2, (r2x * radius + r2y * leg) / dist2
            rx, ry = (r2x * leg + r2y * radius) / dist2, (-r2x * radius + r2y * leg) / dist2
        else:
            if convex[o1]:
                leg = np.sqrt(dist1 - radius_sq)
                lx, ly = (r1x * leg - r1y * radius) / dist1, (r1x * radius + r1y * leg) / dist1
            else:
                lx, ly = -directions[o1, 0], -directions[o1, 1]
            if convex[o2]:
                leg = np.sqrt(dist2 - radius_sq)
                rx, ry = (r2x * leg + r2y * radius) / dist2, (-r2x * radius + r2y * leg) / dist2
            else:
                rx, ry = directions[o1, 0], directions[o1, 1]

        # Uma perna não pode entrar na aresta vizinha de um vértice convexo.
        nx, ny = -directions[prevs[o1], 0], -directions[prevs[o1], 1]
        left_foreign = False
        if convex[o1] and lx * ny - ly * nx >= 0.0:
            lx, ly = nx, ny
            left_foreign = True
        nx, ny = directions[o2, 0], directions[o2, 1]
        right_foreign = False
        if convex[o2] and rx * ny - ry * nx <= 0.0:
            rx, ry = nx, ny
            right_foreign = True

        # Centros de corte e projeção da velocidade atual no obstáculo de velocidade.
        cax, cay = inv * (points[o1, 0] - pos[0]), inv * (points[o1, 1] - pos[1])
        cbx, cby = inv * (points[o2, 0] - pos[0]), inv * (points[o2, 1] - pos[1])
        ux, uy = cbx - cax, cby - cay
        same = o1 == o2
        t = 0.5 if same else ((vel[0] - cax) * ux + (vel[1] - cay) * uy) / (ux * ux + uy * uy)
        t_left = (vel[0] - cax) * lx + (vel[1] - cay) * ly
        t_right = (vel[0] - cbx) * rx + (vel[1] - cby) * ry

        if (t < 0.0 and t_left < 0.0) or (same and t_left < 0.0 and t_right < 0.0):
            wx, wy = vel[0] - cax, vel[1] - cay
            norm = np.sqrt(wx * wx + wy * wy)
            wx, wy = wx / norm, wy / norm
            lines[count, 0], lines[count, 1] = cax + radius * inv * wx, cay + radius * inv * wy
            lines[count, 2], lines[count, 3] = wy, -wx
            count += 1
            continue
        if t > 1.0 and t_right < 0.0:
            wx, wy = vel[0] - cbx, vel[1] - cby
            norm = np.sqrt(wx * wx + wy * wy)
            wx, wy = wx / norm, wy / norm
            lines[count, 0], lines[count, 1] = cbx + radius * inv * wx, cby + radius * inv * wy
            lines[count, 2], lines[count, 3] = wy, -wx
            count += 1
            continue

        if t < 0.0 or t > 1.0 or same:
            d_cut = np.inf
        else:
            d_cut = (vel[0] - cax - t * ux) ** 2 + (vel[1] - cay - t * uy) ** 2
        if t_left < 0.0:
            d_left = np.inf
        else:
            d_left = (vel[0] - cax - t_left * lx) ** 2 + (vel[1] - cay - t_left * ly) ** 2
        if t_right < 0.0:
            d_right = np.inf
        else:
            d_right = (vel[0] - cbx - t_right * rx) ** 2 + (vel[1] - cby - t_right * ry) ** 2

        if d_cut <= d_left and d_cut <= d_right:
            dx, dy = -directions[o1, 0], -directions[o1, 1]
            bx, by = cax, cay
        elif d_left <= d_right:
            if left_foreign:
                continue
            dx, dy = lx, ly
            bx, by = cax, cay
        else:
            if right_foreign:
                continue
            dx, dy = -rx, -ry
            bx, by = cbx, cby
        lines[count, 0], lines[count, 1] = bx - radius * inv * dy, by + radius * inv * dx
        lines[count, 2], lines[count, 3] = dx, dy
        count += 1
    return count


@njit(cache=True)
def orca_lines(
    index, pos, vel, radius, max_speed, dt,
    hard_lines,
    points, directions, nexts, prevs, convex, circle_pos, circle_radii, tau_obst,
    other_pos, other_vel, other_radii, shares, neighbor_dist, max_neighbors, tau,
):  # fmt: skip
    """Todas as restrições de um robô: (linhas, quantas são duras)."""
    n_others = other_pos.shape[0]
    capacity = hard_lines.shape[0] + points.shape[0] + circle_pos.shape[0] + n_others
    lines = np.empty((capacity, 4))
    count = hard_lines.shape[0]
    lines[:count] = hard_lines
    count += _obstacle_lines(
        pos, vel, radius, max_speed, tau_obst,
        points, directions, nexts, prevs, convex, lines[count:],
    )  # fmt: skip

    for c in range(circle_pos.shape[0]):
        rel_x, rel_y = circle_pos[c, 0] - pos[0], circle_pos[c, 1] - pos[1]
        combined = radius + circle_radii[c]
        dist = np.sqrt(rel_x * rel_x + rel_y * rel_y)
        if dist >= tau_obst * max_speed + combined:
            continue
        if dist <= combined:  # em contato: só não avançar (como nos vértices da RVO2)
            lines[count, 0], lines[count, 1] = 0.0, 0.0
            lines[count, 2], lines[count, 3] = -rel_y / dist, rel_x / dist
        else:
            _agent_line(
                rel_x, rel_y, vel[0], vel[1], 0.0, 0.0, combined, tau_obst, 1.0, dt, lines[count]
            )
        count += 1
    num_hard = count

    # Vizinhos: os ``max_neighbors`` mais próximos dentro de ``neighbor_dist``.
    order = np.empty(n_others, dtype=np.int64)
    dist_sq = np.empty(n_others)
    found = 0
    for j in range(n_others):
        if j == index:
            continue
        rel_x, rel_y = other_pos[j, 0] - pos[0], other_pos[j, 1] - pos[1]
        d = rel_x * rel_x + rel_y * rel_y
        if d >= neighbor_dist * neighbor_dist:
            continue
        k = found
        while k > 0 and d < dist_sq[k - 1]:
            dist_sq[k], order[k] = dist_sq[k - 1], order[k - 1]
            k -= 1
        dist_sq[k], order[k] = d, j
        found += 1
    for k in range(min(found, max_neighbors)):
        j = order[k]
        _agent_line(
            other_pos[j, 0] - pos[0], other_pos[j, 1] - pos[1], vel[0], vel[1],
            other_vel[j, 0], other_vel[j, 1], radius + other_radii[j], tau, shares[j], dt,
            lines[count],
        )  # fmt: skip
        count += 1
    return lines[:count], num_hard


def polygon_edges(polygons: list[np.ndarray]) -> tuple[np.ndarray, ...]:
    """Vértices encadeados de ``RVOSimulator::addObstacle``: ponto, direção, vizinhos, convexo."""
    points, directions, nexts, prevs, convex = [], [], [], [], []
    for polygon in polygons:
        base, n = len(points), len(polygon)
        for i in range(n):
            before, here, after = polygon[i - 1], polygon[i], polygon[(i + 1) % n]
            edge = after - here
            left = (before[0] - after[0]) * (here[1] - before[1]) - (before[1] - after[1]) * (
                here[0] - before[0]
            )
            points.append(here)
            directions.append(edge / np.linalg.norm(edge))
            nexts.append(base + (i + 1) % n)
            prevs.append(base + (i - 1) % n)
            convex.append(n == 2 or left >= 0.0)
    return (
        np.array(points, dtype=np.float64).reshape(-1, 2),
        np.array(directions, dtype=np.float64).reshape(-1, 2),
        np.array(nexts, dtype=np.int64),
        np.array(prevs, dtype=np.int64),
        np.array(convex, dtype=np.bool_),
    )


# ============================================================================
class PyORCA:
    """Planejador ORCA. Cada robô decide sozinho, a partir de posições e velocidades atuais.

    Os padrões são os da RVO2. ``base_bias`` e ``noise_scale`` (rad) não existem nela: giram a
    velocidade preferida e só são usados com os valores calibrados do benchmark
    (``CALIBRATED`` em ``src/bench/controllers.py``).
    """

    def __init__(
        self,
        dt: float = 0.1,
        v_max: float = 1.5,
        t_h: float = TIME_HORIZON,
        t_h_obst: float = TIME_HORIZON_OBST,
        d_max: float = NEIGHBOR_DIST,
        max_neighbors: int = MAX_NEIGHBORS,
        perturbation: float = PERTURBATION,
        base_bias: float = 0.0,
        noise_scale: float = 0.0,
    ) -> None:
        self.dt = float(dt)
        self.v_max = float(v_max)
        self.t_h = float(t_h)
        self.t_h_obst = float(t_h_obst)
        self.d_max = float(d_max)
        self.max_neighbors = int(max_neighbors)
        self.perturbation = float(perturbation)
        self.base_bias = float(base_bias)
        self.noise_scale = float(noise_scale)
        self._polygons: list[np.ndarray] | None = None
        self._edges = polygon_edges([])
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(int(seed or 0))

    def _obstacle_edges(self, polygons: list[np.ndarray]) -> tuple[np.ndarray, ...]:
        if self._polygons is not polygons:  # os polígonos só mudam de um episódio para outro
            self._polygons = polygons
            self._edges = polygon_edges(polygons)
        return self._edges

    def preferred_velocity(
        self, position: np.ndarray, goal: np.ndarray, n_robots: int
    ) -> np.ndarray:
        """Aponta para a meta; a perturbação minúscula desfaz simetrias, como na RVO2."""
        v_pref = preferred_velocity(position, goal, self.v_max)
        angle = self._rng.uniform(0.0, 2.0 * np.pi)
        size = self._rng.uniform(0.0, self.perturbation)
        v_pref = v_pref + size * np.array([np.cos(angle), np.sin(angle)])
        if self.base_bias == 0.0 and self.noise_scale == 0.0:
            return v_pref
        # Ruído angular determinístico: cada posição tem o seu valor em [-noise_scale, noise_scale].
        noise = self.noise_scale * np.sin(12.9898 * position[0] + 78.233 * position[1])
        return rotated(v_pref, angular_bias(self.base_bias, n_robots) + noise)

    def constraints(
        self,
        index: int,
        positions: np.ndarray,
        velocities: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles,
        max_speed: float,
    ) -> tuple[np.ndarray, int]:
        """Restrições do robô ``index``: (linhas, quantas delas são duras)."""
        n_robots = len(positions)
        return orca_lines(
            index, positions[index], velocities[index], float(radii[index]), max_speed, self.dt,
            np.empty((0, 4)),
            *self._obstacle_edges(obstacles.polygons),
            obstacles.circle_pos, obstacles.circle_radii, self.t_h_obst,
            np.concatenate([positions, obstacles.moving_pos]),
            np.concatenate([velocities, obstacles.moving_vel]),
            np.concatenate([radii, obstacles.moving_radii]),
            np.concatenate([np.full(n_robots, 0.5), np.ones(len(obstacles.moving_pos))]),
            self.d_max, self.max_neighbors, self.t_h,
        )  # fmt: skip

    def compute_velocity(
        self,
        index: int,
        positions: np.ndarray,
        velocities: np.ndarray,
        goals: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:
        """Nova velocidade (no mundo) do robô ``index``."""
        lines, num_hard = self.constraints(
            index, positions, velocities, radii, obstacles, self.v_max
        )
        result = np.empty(2)
        v_pref = self.preferred_velocity(positions[index], goals[index], len(positions))
        solve(lines, num_hard, self.v_max, v_pref, result)
        return result

    def compute_velocities(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        goals: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:
        """Novas velocidades (N, 2) de todos os robôs."""
        return np.stack(
            [
                self.compute_velocity(i, positions, velocities, goals, radii, obstacles)
                for i in range(len(positions))
            ]
        )
