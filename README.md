# MinerBot

Agente autônomo de mineração no Minecraft Java, treinado por aprendizado por imitação. A política combina visão computacional (`CNN + GRU + Multi-Head`) para prever teclas e movimentos do mouse a partir de gravações do jogador.

## Caso de uso: servidores Rankup

Em servidores Rankup, a mineração costuma ocorrer em áreas formadas por grandes blocos de minérios, em ciclos repetidos de mineração e progressão. Isso difere da exploração de cavernas do Minecraft padrão. O MinerBot aprende padrões de movimento, mira e teclas a partir do comportamento gravado, sem depender de uma rota fixa codificada para cada mina.

## Requisitos e instalação

- Windows (captura `dxcam`, Raw Input `WM_INPUT` e comandos `SendInput` usam APIs nativas).
- Python `>= 3.10` e Minecraft Java Edition.
- CUDA é opcional; o treinamento também pode usar CPU.

Na raiz do projeto, crie/ative um ambiente virtual e instale:

```powershell
pip install -e ".[dev]"
minerbot --help
```

Os dados ficam em `./workspace/` por padrão. Defina `MINERBOT_WORKSPACE` para apontar para outro diretório; alternativamente, passe `--workspace` antes do comando.

## Início rápido

1. Grave sessões curtas no Minecraft: `minerbot record --name mina_ferro_0_50`. Veja [Gravação](docs/01-gravacao.md).
2. Confira os ranges gravados: `minerbot sessions coverage`.
3. Treine: `minerbot train --name v1_base --epochs 20 --batch-size 16`. Veja [Treinamento](docs/02-treinamento.md).
4. Valide e teste sem enviar comandos: `minerbot validate --model v1_base` e `minerbot play --model v1_base --dry-run`. Veja [Validação e execução](docs/03-validacao-e-execucao.md).
5. Execute no jogo: `minerbot play --model v1_base`.

São necessárias pelo menos duas sessões gravadas para separar treino e validação por sessão.

## Mapa da documentação

| Etapa | Guia |
| --- | --- |
| Gravar dados | [01 — Gravação](docs/01-gravacao.md) |
| Treinar e retomar modelos | [02 — Treinamento](docs/02-treinamento.md) |
| Avaliar, executar e coletar correções | [03 — Validação e execução](docs/03-validacao-e-execucao.md) |
| Entender arquivos e workspace | [04 — Dados e workspace](docs/04-dados-e-workspace.md) |

## Referência rápida de comandos

| Comando | Uso |
| --- | --- |
| `minerbot record` | Grava tela, teclado e mouse a 20 Hz. |
| `minerbot workflow` | Grava uma sessão e inicia o treinamento ao terminar. |
| `minerbot sessions coverage` | Resume sessões e cobertura por range no nome. |
| `minerbot sessions after "21/12/2026 14:30"` | Lista sessões criadas a partir da data/hora informada (horário de Brasília). |
| `minerbot sessions rename "antigo=novo;antigo2=novo2"` | Renomeia sessões e atualiza as referências salvas nos modelos. |
| `minerbot sessions unlock --sessions "nome1;nome2"` / `--all` | Desbloqueia sessões que permaneceram em `LOCKED`. |
| `minerbot train` | Treina um modelo novo. |
| `minerbot finetune` | Faz fine-tuning e salva em outro modelo. |
| `minerbot resume` | Retoma um treinamento interrompido. |
| `minerbot validate` | Calcula métricas; aceita `--replay` e `--save-md`. |
| `minerbot play` | Executa o agente; aceita `--dry-run`, `--correct` e `--auto-reset`. |
| `minerbot status` | Lista sessões, correções e modelos. |
| `minerbot --help` / `minerbot --version` | Mostra ajuda ou versão. |

Use `minerbot <comando> --help` para ver as opções de cada comando.

## Desenvolvimento e testes

Execute a suíte automatizada com:

```powershell
pytest -v
```

O código do pacote fica em `src/minerbot/`, os testes em `tests/` e os guias em `docs/`.
