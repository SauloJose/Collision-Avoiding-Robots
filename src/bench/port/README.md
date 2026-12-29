# Port do HeDCA-Bench para ROS 2 e CoppeliaSim (esqueleto)

Versão inicial, para estudo. No benchmark, o IR-Sim move os robôs. Aqui quem move é o
**CoppeliaSim**, e o método conversa com ele por **tópicos ROS 2**. Os métodos (`conf/methods`), os
cenários (`environments/`), as sementes, o ruído e as métricas são os mesmos arquivos do benchmark:
nada fora desta pasta foi alterado.

> **Antes de usar com ROS 2:** o nó `simulator` tem um bug conhecido e ainda não corrigido, que o
> impede de iniciar. São duas trocas de nome, em [Problemas conhecidos](#problemas-conhecidos).
> O modo sem ROS 2 funciona como está.

## Visão geral

```text
          processo "simulator"                              processo "controller"
 ┌─────────────────────────────────────┐             ┌──────────────────────────────┐
 │ simulator_node.py                   │  /rN/odom   │ controller_node.py           │
 │   episode.py      passo e métricas  │ ──────────> │   team_controller.py         │
 │   world.py        espelho (real)    │             │     world.py  espelho        │
 │   coppelia_scene.py                 │ /rN/cmd_vel │     método do benchmark      │
 └───────────────┬─────────────────────┘ <────────── │     (orca, dwa, nhorca...)   │
                 │ ZMQ Remote API                    └──────────────────────────────┘
            CoppeliaSim
```

`run_local.py` faz o mesmo laço num único processo, sem ROS 2.

### A ideia central: o mundo espelho

Os planejadores e o `MetricCollector` não recebem vetores: leem `sim.robot_list` e
`sim.obstacle_list`, objetos do IR-Sim. Em vez de reescrever todos, o port mantém um mundo do IR-Sim
como **estrutura de dados**, criado do mesmo YAML e da mesma semente, em `step_mode = "external"`:
os estados são escritos de fora, e `sim.step()` só atualiza geometria, sensores e contatos.

Há dois espelhos: o do simulador guarda o estado verdadeiro, usado nas métricas; o do controlador
guarda o que chegou pelos tópicos. O preço é que o **IR-Sim continua sendo dependência** dos dois nós.

### Um passo do episódio

1. O `simulator` publica o estado de todos os corpos, com o tempo simulado no `stamp`.
2. O `controller` espera os estados de todos com o mesmo `stamp`, atualiza o espelho e chama o método.
3. Ele publica um comando por robô, **com o mesmo `stamp`**.
4. Quando os comandos de todos chegam, o `simulator` os limita, move os corpos no CoppeliaSim, avança
   um `step_time` do YAML (0,1 s = 2 passos de 0,05 s), lê as poses de volta e atualiza as métricas.

É um passo travado (*lockstep*): atraso de rede ou método lento não mudam o resultado, só a duração
real. Se o controlador entra depois, o estado é republicado a cada 0,5 s até haver resposta.

O episódio termina como no benchmark: todos chegaram, todos pararam (chegada ou colisão) ou
`max_steps`. Como lá, um robô que colide fica parado.

## Arquivos, em ordem sugerida de leitura

| Arquivo | O que faz | Usa ROS? | Usa CoppeliaSim? |
|---|---|:-:|:-:|
| `coppelia_ros2_port/world.py` | `EpisodeOptions` (o que define um episódio), `BodyState` (pose e velocidade) e `MirrorWorld` | | |
| `coppelia_ros2_port/team_controller.py` | Estados → comandos `(N, 2)`, com o método do benchmark | | |
| `coppelia_ros2_port/episode.py` | Comandos → movimento → métricas; fim do episódio e JSON | | |
| `coppelia_ros2_port/run_local.py` | O laço completo, sem ROS 2 | | x |
| `coppelia_ros2_port/coppelia_scene.py` | Cria a cena, move, avança e lê as poses | | x |
| `coppelia_ros2_port/ros_messages.py` | Nomes dos tópicos e conversão das mensagens | x | |
| `coppelia_ros2_port/simulator_node.py` | Nó do simulador | x | x |
| `coppelia_ros2_port/controller_node.py` | Nó do método | x | |
| `coppelia_ros2_port/kinematics.py` | Rodas, ângulos e quaternions | | |
| `coppelia_ros2_port/benchmark_path.py` | Acha o repositório, para importar `src.*` | | |
| `coppelia_ros2_port/coppelia_bridge.py` | Primeira ponte, de um robô só ([abaixo](#a-ponte-de-um-robô)) | x | x |
| `launch/benchmark.launch.py` | Inicia `simulator` e `controller` | x | |
| `launch/coppelia_bridge.launch.py` | Inicia a ponte de um robô | x | |
| `test/` | Conversões, e paridade com o benchmark | | |

`episode.py` só conhece a interface `Scene` (`build`, `place`, `drive`, `advance`, `measure`, `close`).
Outro simulador, como o Gazebo, seria outra classe com esses métodos.

## Tópicos

| Tópico | Mensagem | Quem publica | Conteúdo |
|---|---|---|---|
| `/rN/odom` | `nav_msgs/Odometry` | simulator | Pose no mundo (`map`) e velocidade no frame do robô |
| `/obstacle_N/odom` | `nav_msgs/Odometry` | simulator | O mesmo, para cada obstáculo móvel |
| `/rN/cmd_vel` | `geometry_msgs/TwistStamped` | controller | Comando na cinemática **do método** |
| `/clock` | `rosgraph_msgs/Clock` | simulator | Tempo simulado |

- Método `diff`: `linear.x` = v e `angular.z` = w. Método `omni`: `linear.x` = frente e
  `linear.y` = lateral.
- Num cenário misto, o robô recebe o comando na cinemática do método, e quem converte é o simulador,
  com o `onboard_converter` do benchmark.
- Obstáculos estáticos e objetivos não passam por tópicos: os dois nós leem o mesmo YAML. Por isso
  `method`, `scenario`, `episode` e `seed` devem ser iguais neles. O launch garante isso, e o
  controlador recusa posições iniciais diferentes.
- `/rN/odom` é a posição verdadeira. O ruído de percepção dos cenários `_low/_medium/_high` é aplicado
  dentro do controlador, como no benchmark.

## Os dois modos de movimento (`drive`)

| | `kinematic` (padrão) | `dynamic` |
|---|---|---|
| Robôs `diff` | Pose calculada com as equações do IR-Sim e escrita na cena | Corpo com duas rodas motorizadas, movido pelo motor de física (Bullet) |
| Robôs `omni` | Idem | **Continuam cinemáticos** |
| Para que serve | Conferir o port: deve repetir o benchmark | Ver o efeito de inércia, torque e escorregamento |

Os obstáculos móveis usam o comportamento RVO do IR-Sim nos dois modos, e são cinemáticos. As medidas do robô com rodas (raio, torque, densidade) são
constantes no início de `coppelia_scene.py`. **Escolhi valores plausíveis, não os de um robô real.**

A cena é criada por código sob o objeto `/HeDCA`, apagado e recriado a cada execução. Verde = omni,
azul = diff, vermelho = obstáculo móvel, cinza = estático, amarelo = objetivo.

## Instalação

1. **Benchmark**, como no [README principal](../../../README.md#installation).
2. **CoppeliaSim** aberto; o servidor ZMQ Remote API já inicia com ele, na porta 23000.
3. **Cliente Python**, no mesmo ambiente do benchmark: `pip install coppeliasim-zmqremoteapi-client`
4. **ROS 2**, só para os nós. Para Ubuntu 26.04, a versão é a
   [Lyrical](https://docs.ros.org/en/lyrical/Installation/Ubuntu-Install-Debs.html).

O ROS 2 e o benchmark precisam estar no **mesmo Python**. No Ubuntu, o caminho usual é um ambiente
criado com `python3 -m venv --system-site-packages` depois de carregar o ROS 2, compilando com
`python -m colcon`. Essa combinação não foi testada (veja [O que foi testado](#o-que-foi-testado)).

## Como executar

### Sem ROS 2 (comece por aqui)

Com o CoppeliaSim aberto e a simulação parada, de preferência numa cena vazia:

```bash
cd src/bench/port
python -m coppelia_ros2_port.run_local --method orca --scenario H_env2 --real-time
python -m coppelia_ros2_port.run_local --method nhorca --scenario NH_R6_env0 --drive dynamic
```

`--help` lista as opções. Sem `--real-time`, roda o mais rápido possível.

### Com ROS 2

Depois de corrigir o [problema 1](#problemas-conhecidos):

```bash
cd src/bench/port
python -m colcon build --symlink-install
source install/setup.bash
export HEDCA_ROOT=/caminho/do/repositorio   # se o pacote não achar o benchmark sozinho
ros2 launch coppelia_ros2_port benchmark.launch.py method:=orca scenario:=H_env2 real_time:=true
```

| Argumento | Padrão | Significado |
|---|---|---|
| `method`, `scenario` | `orca`, `H_env2` | Nomes do benchmark |
| `episode`, `seed` | `1`, `0` | Episódio (a partir de 1) e semente base |
| `max_steps` | `500` | Limite de passos |
| `drive` | `kinematic` | `kinematic` ou `dynamic` |
| `real_time` | `false` | Não rodar mais rápido que o tempo real |
| `host`, `port` | `localhost`, `23000` | Endereço do CoppeliaSim |
| `output` | vazio | JSON do resultado |

Para inspecionar: `ros2 topic list`, `ros2 topic echo /r0/odom`, `ros2 topic echo /r0/cmd_vel`.

**Resultado:** um JSON por episódio, em `output_dir/COPPELIA/<método>/`, com as métricas do
[benchmark](../README.md#metrics). O tempo de decisão só entra no JSON do `run_local`; no ROS 2, o
controlador o imprime ao sair.

### Testes

```bash
cd src/bench/port
python -m unittest discover -s test
```

Não precisam de ROS 2 nem do CoppeliaSim. `test_episode.py` troca a cena por uma ideal e compara com o
laço do benchmark, passo a passo.

## O que foi testado

Em 29/12/2026, no Windows 11, com CoppeliaSim 4.10 sem janela:

| Verificação | Resultado |
|---|---|
| 11 testes unitários | Passam. Posições iguais às do benchmark (tolerância de 1e-6) com ORCA e NH-ORCA, em cenários omni, diff, misto e com ruído |
| `run_local`, `kinematic` | ORCA em `H_env2`: 6/6 chegam em 146 passos. ORCA em `env1`: 14/14 em 145 |
| `run_local`, `dynamic` | NH-ORCA em `NH_R6_env0`: 6/6, sem colisão, 183 passos. ORCA em `env1`: só 9/14 (problema 3) |
| `colcon build` | Compila com ROS 2 Jazzy |
| `benchmark.launch.py` | **Falha como está** (problema 1). Numa cópia com a correção, `H_env2` deu as mesmas métricas do `run_local` |

**Não testado:** Linux, ROS 2 Lyrical, `--symlink-install`, a ponte de um robô, os métodos aprendidos
(HPSTN, RL-RVO, Hybrid-RL), os demais métodos e cenários, e waypoints.

## Problemas conhecidos

1. **O nó `simulator` não inicia** (`TypeError` em `create_timer`). `self._clock` sobrescreve um
   atributo interno de `rclpy.Node`. Em `simulator_node.py`, troque as duas ocorrências de
   `self._clock` por outro nome, como `self._clock_publisher`. Em `controller_node.py`,
   `self._publishers` tem o mesmo conflito; renomeie também, por exemplo para
   `self._command_publishers`. A cópia testada tinha as duas trocas.
2. **No Windows, o `controller` pode continuar rodando** depois que o launch termina, porque o launch
   não consegue enviar `SIGINT`. Encerre-o antes do próximo episódio: ele responderia aos mesmos tópicos.
3. **ORCA em `env1` com `dynamic`: 9/14 chegam em 300 passos**, sem colisão; no `kinematic`, 14/14.
   A causa não foi investigada. Uma hipótese é a inércia somada ao conversor omni → diff.
4. **Os robôs com rodas aparecem pretos**, e não azuis: a cor não se aplica ao corpo composto. É só
   visual.
5. **O e-mail em `package.xml` e `setup.py` é fictício** (`maintainer@example.com`). O `colcon` exige
   um endereço válido; coloque o seu.

## Limites desta versão

- **O LiDAR não é do CoppeliaSim.** Os métodos que o usam recebem o do espelho (raios sobre a
  geometria 2D), e não há tópico `/rN/scan`.
- **Um nó decide pelo time todo**, como no benchmark. Cada robô decide com a sua própria informação,
  mas não há um nó por robô.
- **Um episódio por execução.** Não há agregação entre episódios nem os CSVs do benchmark.
- **O plano é 2D**: tudo tem 0,3 m de altura.
- **Não há TF** nem configuração do RViz.
- No modo `dynamic`, os obstáculos móveis reagem à posição que os robôs tinham no início do passo.
- Com LiDAR ruidoso, o resultado pode diferir do benchmark mesmo no `kinematic`: cada processo tem o
  seu gerador aleatório.

## Decisões que ficam para você

A lista completa do que falta para usar a física e os sensores do CoppeliaSim, por etapas, está em
[`docs/README.md`](docs/README.md).

| Decisão | O que está agora | Alternativa e custo |
|---|---|---|
| Manter o IR-Sim como espelho? | Sim: reaproveita métodos e métricas sem alterá-los | Uma classe própria com os mesmos atributos: tira a dependência, mas os métodos aprendidos usam mais partes do IR-Sim |
| Passo travado ou tempo real? | Travado: reprodutível | Usar o último comando recebido: mais próximo de um robô real, mas o atraso passa a afetar o resultado |
| Um controlador ou um por robô? | Um | Um por robô: descentralizado também no ROS, com N processos e estado interno a separar |
| Qual robô real? | Um modelo genérico com rodas | Modelos do CoppeliaSim (Pioneer, por exemplo): mais realistas, mas mudam a geometria dos cenários |
| Física para os omni? | Não | Rodas mecanum ou juntas planas |
| LiDAR | Do espelho | Sensor do CoppeliaSim publicado em `/rN/scan` |

Uma ordem possível: ler `world.py` e `episode.py`; rodar o `run_local` com janela; corrigir o problema 1
e rodar o launch; e só então decidir sobre física e LiDAR.

## A ponte de um robô

`coppelia_bridge.py` já existia e não faz parte do fluxo acima. Ela liga **um** robô diferencial de uma
cena sua a `cmd_vel` (`geometry_msgs/Twist`) e `odom`, em tempo real, e é útil para estudar o transporte
isoladamente. Só o launch dela mudou: importava `ParameterValue` do módulo errado.

```bash
ros2 launch coppelia_ros2_port coppelia_bridge.launch.py \
  base_path:=/Pioneer_p3dx \
  left_wheel_path:=/Pioneer_p3dx/leftMotor \
  right_wheel_path:=/Pioneer_p3dx/rightMotor
ros2 topic pub --rate 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}, angular: {z: 0.0}}"
```

- Confira os caminhos na hierarquia da cena; as juntas devem aceitar controle de velocidade.
- Sem comando novo por `command_timeout` (0,5 s), as rodas param.
- O launch aceita `host`, `port` e os três caminhos. Os outros parâmetros do nó (`wheel_radius` 0,0975 m,
  `wheel_separation` 0,381 m, `max_wheel_speed`, `left_wheel_sign`, `right_wheel_sign`, `update_rate`,
  `start_simulation`...) estão no início de `coppelia_bridge.py`.
- Por padrão ela inicia a simulação, se estiver parada, e ao sair para apenas a que iniciou.
