# Próximas etapas do port: usar a física e os sensores do CoppeliaSim

Lista de pontos para analisar, decidir e garantir, aos poucos. **Nada daqui está implementado.** O que
existe hoje está no [README do port](../README.md).

Marque `[x]` quando decidir ou concluir, e anote a escolha na linha **Decisão**.

## 1. De onde vem cada informação

| Informação | Hoje | Objetivo | Etapa |
|---|---|---|---|
| Pose dos robôs | Lida do CoppeliaSim; no `kinematic`, é a que as equações do IR-Sim mandaram | Resultado da física | feita para `diff` no `dynamic` |
| Velocidade dos `diff` com rodas | Medida no CoppeliaSim | Igual | feita |
| Velocidade dos `omni` e obstáculos móveis | A comandada | Medida | D |
| Colisões e parada do robô | Geometria 2D do IR-Sim | Contatos do CoppeliaSim | B |
| Distância mínima (*clearance*) | Geometria 2D do IR-Sim | A decidir | B |
| LiDAR | Raios sobre a geometria 2D | Sensor do CoppeliaSim | C |
| Decisão dos obstáculos móveis | RVO do IR-Sim | Pode continuar | D |
| Objetivos e mapa estático | YAML | Pode continuar | - |

O IR-Sim continua como o **formato de dados** que os métodos leem. O que muda é quem preenche os dados.

## 2. Quais arquivos mudam

Tudo cabe dentro de `src/bench/port`. **Não é preciso alterar os métodos nem o benchmark.**

| Arquivo | A. Base | B. Colisões | C. LiDAR | D. Física | E. Robô real |
|---|:-:|:-:|:-:|:-:|:-:|
| `simulator_node.py` | x | | x | | |
| `controller_node.py` | x | | x | | |
| `coppelia_scene.py` | | x | x | x | x |
| `episode.py` | | x | x | x | |
| `world.py` | | x | x | | |
| `team_controller.py` | | | x | | |
| `run_local.py` | | | x | | |
| `ros_messages.py` | | talvez | x | | |
| `package.xml` | x | | x | | |
| `launch/` | | | opções novas | opções novas | opções novas |
| `test/` | | x | x | x | x |

As etapas B e C também mudam a interface `Scene`, em `episode.py`. A cena ideal de
`test/test_episode.py` precisa acompanhar.

## 3. Etapas

### A. Base: fazer funcionar o que já existe

- [ ] Corrigir os nomes `self._clock` e `self._publishers`
      ([problema 1](../README.md#problemas-conhecidos)). Sem isso, o ROS 2 não roda.
- [ ] Colocar um e-mail válido em `package.xml` e `setup.py`.
- [ ] Rodar o launch no Linux, com a versão do ROS 2 que você vai usar.
- [ ] Rodar os outros métodos em `kinematic`. Só ORCA e NH-ORCA foram testados.
- [ ] Descobrir por que o ORCA em `env1`, no `dynamic`, leva só 9 dos 14 robôs ao objetivo.
      Primeiro teste: um robô sozinho, seguindo comandos `omni` pelo conversor.

**Pronto quando:** `run_local` e launch dão as mesmas métricas no `kinematic`, em cada método que você
vai usar.

### B. Colisões pelo CoppeliaSim

Vem primeiro por não exigir tópico novo para a maioria dos métodos.

**O que muda**
- [ ] `coppelia_scene.py`: um método que devolve os pares em contato, com os nomes dos corpos. Opções:
      `sim.checkCollision` (sobreposição das formas) ou os contatos do motor de física.
- [ ] `episode.py`: contar esses pares. O caminho mais limpo é uma subclasse de `MetricCollector` no port,
      que troque só a detecção.
- [ ] `episode.py`: a parada (`_command`) e o fim do episódio (`_is_over`, por `sim.done()`) usam o
      `stop_flag` do IR-Sim, recalculado a cada `sim.step()`. Têm que seguir os contatos novos.

**Cuidados**
- [ ] O HPSTN lê `robot.collision_flag`, e o NH-ORCA recebe o `stop_flag`, **no controlador**. Se o
      simulador e o controlador detectarem contatos diferentes, os dois discordam. Decida se o contato
      precisa ir por um tópico.
- [ ] Contatos com o chão não contam, nem os entre as rodas e o corpo do mesmo robô.
- [ ] Dois corpos estáticos não geram contato no motor de física. No `kinematic`, robôs, paredes e
      obstáculos são todos estáticos: ali, só a sobreposição de formas serve.
- [ ] Um contato rápido pode começar e acabar entre duas leituras: há 2 passos do CoppeliaSim por passo
      do método, e vários passos internos de física em cada um. Decida em qual deles ler.
- [ ] Um contato que oscila (toca, solta, toca) contaria várias vezes. O benchmark conta quando começa.

**Decisões**
1. Depois de colidir, o robô para (regra do benchmark) ou a física segue?
   Parar mantém a métrica comparável; seguir é mais realista, mas muda o significado dela.
   **Decisão:** ...
2. O *clearance* continua 2D pelo IR-Sim, ou usa `sim.checkDistance`?
   Manter é mais simples, e as formas são as mesmas enquanto os robôs forem prismas.
   **Decisão:** ...

**Pronto quando:** dois robôs postos frente a frente dão exatamente 1 colisão; um encostado na parede dá 1
estática; um episódio limpo dá 0.

### C. LiDAR do CoppeliaSim

É a etapa que mexe em mais arquivos, e a que mais muda os métodos que decidem por LiDAR.

**Como cada método obtém o LiDAR**

| Método | De onde lê | Formato | Como entregar a leitura |
|---|---|---|---|
| HPSTN | `robot.lidar` (sensor do IR-Sim): `range_data`, `angle_list`, `lidar_origin` | 180 feixes, 180°, 5 m | Escrever em `robot.lidar.range_data` |
| Heter-CA | `WorldLidar`, que **calcula os próprios raios** | 220°, 3,5 m; feixes definidos no método | Trocar o `scan_team` do objeto |
| Hybrid-RL | `WorldLidar`, idem | 512 feixes, 180°, 6 m | Trocar o `scan_team` do objeto |
| ORCA, RVO, VO, AVOCADO, S-ORCA, NH-ORCA, DD-AVOCADO, DWA, RL-RVO | Não usam | - | Nada muda |

O `scan_team` pode ser trocado no objeto já criado (`controller.planner.lidar` no Heter-CA,
`controller.observation_adapter.lidar` no Hybrid-RL), dentro de `team_controller.py`, sem editar `src/lidar.py`.

**O que muda**
- [ ] `coppelia_scene.py`: criar o sensor em cada robô, no formato do método, e ler as distâncias.
- [ ] `episode.py`: entregar as leituras junto dos estados (hoje saem só os `BodyState`).
- [ ] `ros_messages.py`: converter para `sensor_msgs/LaserScan`.
- [ ] `simulator_node.py`: publicar `/rN/scan`, com o mesmo `stamp` do estado.
- [ ] `controller_node.py`: só decidir quando chegarem **estados e scans** daquele `stamp`.
- [ ] `team_controller.py` e `run_local.py`: repassar as leituras.
- [ ] `world.py`: gravar a leitura **depois** de `sim.step()`, que recalcula o LiDAR do IR-Sim.
- [ ] `package.xml`: dependência `sensor_msgs`.

**Cuidados**
- [ ] No primeiro passo, `TeamController.decide` não chama `update`. A primeira leitura precisa de um
      caminho próprio, senão o método começa com o LiDAR do IR-Sim.
- [ ] A ordem dos feixes: de `-fov/2` a `+fov/2`, anti-horário. Se vier invertida, o robô desvia para o
      lado errado **sem nenhum erro**.
- [ ] Um feixe que não atinge nada deve valer o alcance máximo, e não 0 nem infinito.
- [ ] O sensor não pode ver o próprio robô nem os marcadores de objetivo, e deve ver os outros robôs e
      os obstáculos móveis.
- [ ] A altura do sensor deve ficar entre 0 e 0,3 m, a altura dos corpos.
- [ ] A origem é o centro do robô nos três métodos.
- [ ] No `dynamic`, uma inclinação do corpo pode fazer um feixe atingir o chão.
- [ ] O ruído do YAML deve ser aplicado **uma vez só**, seja no simulador, seja no controlador.

**Decisões**
1. Tipo de sensor: sensor de visão (rápido, mas a amostragem em pixels não é uniforme em ângulo),
   sensor de proximidade por raio (exato, mas centenas de leituras por robô) ou um modelo pronto do
   CoppeliaSim (pode não ter o formato que a rede espera).
   **Decisão:** ...
2. Ruído: o do YAML, para comparar com o benchmark, ou o de um sensor real?
   **Decisão:** ...

**Pronto quando:** com os robôs parados e sem ruído, o scan coincide com o do IR-Sim em alguns
cenários, feixe a feixe, dentro de uma tolerância que você definir. Só depois rode um episódio.

### D. Física para os omni e os obstáculos móveis

- [ ] `coppelia_scene.py`: modelo físico do `omni`. Opções: rodas mecanum (realista, mais difícil de
      ajustar) ou juntas planas x, y e giro (simples, sem escorregamento das rodas).
- [ ] `episode.py`: em `_command`, mandar velocidade em vez de impor a pose; em `_measured`, ler a velocidade.
- [ ] Obstáculos móveis: em `step`, o RVO do IR-Sim continua decidindo, mas a pose passa a vir da física.
      O espelho precisa receber de volta a posição real deles, antes da próxima decisão.
- [ ] O `omni` do benchmark não gira. Decida se a física pode girá-lo num contato. O espelho já recebe o
      ângulo, mas a velocidade de giro de um `omni` é descartada em `world.write_state`.

**Decisões**
1. O obstáculo móvel pode ser empurrado por um robô, ou tem força suficiente para não sair do caminho?
   **Decisão:** ...
2. Mecanum ou juntas planas? **Decisão:** ...

**Pronto quando:** cada corpo, sozinho, segue um comando constante com erro conhecido (velocidade e
direção).

### E. Modelo de um robô real

- [ ] Escolher o robô e trocar as constantes do início de `coppelia_scene.py` (hoje são valores plausíveis
      que não vêm de robô nenhum), ou carregar um modelo do CoppeliaSim.
- [ ] Conferir se ele alcança os limites do YAML: 1,5 m/s e 1,5 rad/s em `env1`, por exemplo. Se não
      alcançar, o método planeja comandos que o robô não executa.
- [ ] Conferir se ele cabe no formato do YAML (círculo de 0,2 m de raio ou retângulo de 0,65 x 0,40 m). Se
      não couber, os cenários mudam.
- [ ] Escolher e registrar o motor de física e o passo (hoje Bullet, 0,05 s por passo do CoppeliaSim).

**Decisão:** ...

## 4. Garantias que valem para todas as etapas

- [ ] **Manter o `kinematic` e os testes de paridade.** São eles que separam um erro do port de um efeito
      da física.
- [ ] **Uma mudança por vez, com um interruptor.** Por exemplo, `contacts:=irsim|coppelia` e
      `lidar:=irsim|coppelia`. Assim dá para medir o efeito de cada uma.
- [ ] **Primeiro no `run_local`, depois no ROS 2.**
- [ ] **Registrar no JSON** o que foi usado: `drive`, origem do LiDAR e dos contatos, motor, passo e versão
      do CoppeliaSim. Hoje só o `drive` é gravado.
- [ ] **Repetibilidade:** rodar o mesmo episódio duas vezes no `dynamic` e comparar. Ainda não foi medido.
- [ ] **Tempo:** medir a duração com 14 robôs. Cada leitura é uma chamada ZMQ; se ficar lento, um script
      dentro da cena pode devolver tudo de uma vez.
- [ ] **O tempo de decisão não inclui a simulação do sensor**, como no benchmark.

## 5. Decisões de metodologia

1. **O que o CoppeliaSim responde na dissertação?** Uma proposta: o IR-Sim faz a comparação controlada, e
   o CoppeliaSim mede quanto cada método piora com física e sensor mais realistas.
   **Decisão:** ...
2. **Quais métodos e cenários?** Rodar tudo pode ser caro. Um subconjunto com métodos geométricos e de LiDAR
   já mostraria o efeito. **Decisão:** ...
3. **Quantos episódios?** Um por execução hoje. Para médias e desvios, falta um laço de episódios e a
   agregação (`summarize_episodes`, do benchmark, pode ser reutilizada). **Decisão:** ...
4. **Como comparar com o IR-Sim?** Com as mesmas sementes, os episódios são pareados: dá para comparar um a
   um. **Decisão:** ...
5. **Os métodos serão reajustados para a física?** O benchmark usa os valores dos autores e não os ajusta
   para melhorar o resultado; fazer isso aqui quebraria a regra. **Decisão:** ...

## 6. Ordem sugerida

**A → B → C (HPSTN primeiro, no `run_local`) → D → E**, com uma pausa depois de B e de C para comparar com
o IR-Sim. A decisão 5.1 vem antes de tudo: ela pode dispensar D ou E.

## 7. Registro

| Data | Etapa | Decisão ou resultado | Motivo |
|---|---|---|---|
| | | | |
