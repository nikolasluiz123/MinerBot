# MinerBot

Agente autônomo de mineração no Minecraft baseado em visão computacional e aprendizado por imitação (`CNN + GRU + Multi-Head`), operado pela CLI `minerbot`.

O ciclo inclui gravação de dados, treinamento, validação offline, execução no jogo e correções DAgger. Os guias detalhados estão separados por etapa:

- [Treinamento de modelos](docs/treinamento.md): preparação dos dados, fluxo padrão, opções, retomada e retreino.
- [Validação e correções](docs/validacao.md): métricas, replay, teste no jogo e ciclo de correção.
- [Dados e estado do modelo](docs/dados-do-modelo.md): arquivos do workspace, checkpoints e campos do `state.json`.

## Caso de uso: mineração em servidores Rankup

Em servidores de Minecraft do tipo **Rankup**, a mineração costuma acontecer em áreas formadas por grandes blocos de minérios. Um bloco pode conter um único tipo de minério ou uma combinação de vários tipos. A atividade consiste em minerar esses blocos repetidamente e avançar na progressão do servidor.

Esse cenário é diferente da mineração padrão do Minecraft, em que o jogador explora cavernas e quebra minérios distribuídos pelo mundo. O MinerBot foi criado para aprender, a partir das gravações de um jogador, os padrões de movimento, mira e uso das teclas durante a mineração nesses ambientes, e então reproduzi-los no jogo. Assim, a gravação fornece exemplos do comportamento que o modelo aprende; o agente não depende de uma rota fixa codificada para cada mina.

## Requisitos

- Windows (captura `dxcam`, Raw Input `WM_INPUT` e comandos `SendInput` usam APIs nativas).
- Python `>= 3.10`.
- Minecraft Java Edition. GPU NVIDIA compatível com CUDA é recomendada; o treino também pode usar CPU.

## Instalação

No diretório raiz, crie/ative seu ambiente virtual e instale o pacote:

```powershell
pip install -e ".[dev]"
minerbot --help
```

Por padrão, gravações, correções e modelos ficam em `./workspace/` (ignorado pelo Git). Defina `MINERBOT_WORKSPACE` para usar outro diretório.

## Configuração do Minecraft

O `dxcam` captura a tela e reduz a imagem para `256x144` (16:9). Mantenha o FOV e a sensibilidade do mouse (`mouseSensitivity`) consistentes entre a gravação e a execução, pois o modelo prevê deslocamentos relativos do mouse. MinerBot lê `options.txt` e avisa se `fov`, `mouseSensitivity` ou `rawMouseInput` divergirem durante `minerbot jogar`.

## Gravação de dados

Abra o Minecraft no mundo ou mina desejado e inicie:

```powershell
minerbot gravar
```

Para nomear a sessão e começar pausado:

```powershell
minerbot gravar --nome mina_ferro_01 --pausado
```

A gravação ocorre a 20 Hz e captura frames RGB, teclas `[W, A, S, D, Space, Shift, LMB]` e deslocamento físico do mouse via Raw Input.

- `F6`: pausa ou retoma a gravação (por exemplo, ao abrir inventário ou chat).
- `F7`: descarta os últimos cinco segundos ainda no buffer.
- `F8` ou `Ctrl+C`: encerra e salva em `workspace/sessoes/<nome>/frames.h5`.

Prefira diversas sessões curtas e limpas. Para conferir sessões, correções e modelos existentes, use `minerbot status`.

## Comandos principais

| Comando | Uso |
| --- | --- |
| `minerbot gravar` | Grava tela, teclado e mouse. |
| `minerbot iniciar` | Grava uma sessão e inicia o treino ao encerrar a gravação. |
| `minerbot treinar` | Treina um modelo novo. |
| `minerbot retreinar` | Ajusta um modelo existente com dados adicionais. |
| `minerbot continuar` | Retoma um treino interrompido. |
| `minerbot validar` | Avalia métricas e pode abrir replay com `--replay`. |
| `minerbot jogar` | Executa o agente; inclui `--dry-run` e `--corrigir`. |
| `minerbot status` | Lista sessões, correções e modelos do workspace. |

## Testes automatizados

```powershell
pytest -v
```
