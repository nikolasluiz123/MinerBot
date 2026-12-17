# MinerBot

Agente autônomo de mineração no Minecraft baseado em visão computacional e aprendizado por imitação (`CNN + GRU + Multi-Head`), operado via CLI unificada (`minerbot`).

Todo o ciclo de vida — **gravação de dados, treinamento, retomada, validação offline, execução no jogo e correção via DAgger** — funciona a partir de um único pacote Python, garantindo paridade entre o que o modelo vê no treino e na inferência em tempo real.

---

## Requisitos

- **Sistema Operacional:** Windows (a captura `dxcam`, leitura de mouse via Raw Input `WM_INPUT` e envio de comandos via `SendInput` usam APIs nativas do Windows).
- **Python:** `>= 3.10`.
- **Hardware recomendado:** GPU NVIDIA compatível com CUDA (otimizado para 8 GB de VRAM usando precisão mista AMP) e Minecraft Java Edition.

---

## Instalação

No diretório raiz do projeto, crie/ative seu ambiente virtual e instale o pacote em modo editável:

```powershell
pip install -e ".[dev]"
```

Verifique se o comando global foi registrado corretamente:

```powershell
minerbot --help
```

> **Diretório de trabalho (`workspace/`):** Por padrão, todas as sessões gravadas, correções e modelos ficam em `./workspace/` (ignorado pelo Git). Você pode sobrescrever esse caminho definindo a variável de ambiente `MINERBOT_WORKSPACE`.

---

## Antes de Começar: Configurações do Minecraft (`options.txt`)

Você pode jogar com sua resolução, qualidade gráfica e *resource pack* normais — o `dxcam` captura a tela e faz o *downscale* imediato para `160x90` (16:9).

Porém, **mantenha `FOV` e sensibilidade do mouse (`mouseSensitivity`) consistentes** entre a gravação dos dados e o uso do bot no jogo, pois o modelo prevê deslocamentos relativos `(dx, dy)` em pixels.

O `MinerBot` lê automaticamente o `options.txt` do Minecraft ao gravar, treinar e jogar. Se houver divergência de `fov`, `mouseSensitivity` ou `rawMouseInput` na hora de rodar `minerbot jogar`, um alerta será exibido no terminal.

---

## Fluxo Completo de Uso

### 1. Criação dos Dados (Gravação)

Abra o Minecraft no mundo/mina onde deseja coletar os dados e execute:

```powershell
minerbot gravar
```

Você também pode passar o nome da sessão e iniciar pausado (útil para voltar ao jogo antes de começar a gravar):

```powershell
minerbot gravar --nome mina_ferro_01 --pausado
```

Durante a gravação (a **20 Hz**, sem consumir VRAM):
- **Captura:** frames `160x90` RGB + estado das teclas `[W, A, S, D, Space, Shift, LMB]` + deslocamento físico do mouse via Raw Input.
- **Atalhos globais no jogo:**
  - **`F6`**: Pausar / Retomar a gravação (use ao abrir chat, inventário ou pausar o jogo).
  - **`F7`**: Descartar os **últimos 5 segundos** do buffer em RAM (remove erros acidentais antes de irem para o disco).
  - **`F8`** ou **`Ctrl+C`**: Encerrar a gravação com segurança e salvar em `workspace/sessoes/<nome>/frames.h5`.

> **Dica:** Grave várias sessões curtas e limpas (ex.: 20 a 30 minutos no total, ~24.000 a 36.000 frames) para criar um dataset sólido.

*(Atalho opcional)* Se quiser gravar uma sessão e já emendar o treinamento logo após pressionar `F8`/`Ctrl+C`, use:

```powershell
minerbot iniciar --sessao mina_01 --modelo v1_base --epocas 20
```

---

### 2. Treinamento do Modelo

Siga esta sequência para preparar e treinar um modelo:

1. **Confira a cobertura dos dados por range**. O MinerBot identifica o range pelo sufixo `_inicio_fim` no nome da sessão, por exemplo `mina_ferro_0_50`:

   ```powershell
   minerbot cobertura
   ```

2. **Grave sessões para os ranges que precisam de mais dados**. Use os nomes com o sufixo do range correspondente. Não é necessário prever nem registrar separadamente cada evento aleatório da mina; grave as variações que surgirem durante as subidas. Repita a cobertura para conferir o resultado.

   O treinamento exige pelo menos **duas sessões gravadas** para separar treino e validação sem usar a mesma sessão nos dois conjuntos. Confira também se a distribuição entre ranges representa o que você quer que o modelo aprenda: o comando informa a cobertura, mas não balanceia os dados automaticamente.

3. **Treine o modelo** com as sessões `RECORDED` disponíveis:

   ```powershell
   minerbot treinar --nome v1_base --epocas 20 --batch-size 16
   ```

Opções disponíveis em `minerbot treinar`:
- `--nome`, `-n`: Nome do experimento/modelo (se omitido, será perguntado interativamente).
- `--epocas`, `-e`: Número de épocas (padrão: `20`).
- `--batch-size`, `-b`: Tamanho do batch (padrão: `16`).
- `--backbone`: Arquitetura de visão `timm` (padrão: `mobilenetv3_small_100`).
- `--lr`: Taxa de aprendizado inicial (padrão: `3e-4`).
- `--paciencia`: Épocas consecutivas sem melhora na perda de validação antes de encerrar (padrão: `5`).

O treinamento utiliza janelas temporais de `16` frames (`0.8s`) e separa treino e validação por **sessões inteiras** (80%/20%), evitando que frames da mesma sessão apareçam nos dois conjuntos. Cada modelo novo recebe um split próprio e reproduzível, derivado da seed e do nome do modelo; ao retomar um treino, o split registrado é mantido. Assim, versões novas podem redistribuir as sessões disponíveis entre treino e validação. O `state.json` registra os conjuntos escolhidos, a seed do split, contagens de frames/janelas e histórico de perdas, taxa de aprendizado e duração por época. Os checkpoints são salvos em `workspace/modelos/<nome>/`.

O treinamento monitora a perda de validação e mantém o melhor checkpoint. Se ela não melhorar por `--paciencia` épocas seguidas, o treino para antes de atingir `--epocas`; o modelo salvo continua sendo o da época com melhor validação. O contador também é salvo para que `minerbot continuar` retome o critério corretamente. A mesma opção está disponível em `minerbot retreinar` e `minerbot iniciar`.

4. **Avalie o modelo antes de testar no jogo**:

   ```powershell
   minerbot validar --modelo v1_base
   ```

   O relatório mostra métricas gerais e por sessão/range: F1 das teclas, acurácia do mouse e erro médio aproximado do movimento. Use esses resultados para identificar ranges com desempenho fraco e decidir quais sessões gravar a seguir. Com `--replay`, você também pode inspecionar visualmente uma sessão reservada de validação:

   ```powershell
   minerbot validar --modelo v1_base --replay
   ```

   Para executar uma validação adicional em sessões diferentes das fixadas no modelo, passe os nomes separados por vírgula. A seleção pode incluir sessões de treino; isso serve para diagnóstico e não substitui uma avaliação independente. Use `TIPO:nome` se houver nomes repetidos entre sessões e correções:

   ```powershell
   minerbot validar --modelo v1_base --sessoes mina_nova_201_210,SESSAO:mina_ferro_0_50 --replay
   ```

   Sem `--sessoes`, a validação continua usando o conjunto fixo do modelo.

#### Retomando um treino interrompido

Se um treino for interrompido antes de terminar, você pode retomar exatamente da última época, otimizador, *scheduler* e *scaler* salvos:

```powershell
minerbot continuar
```

Ou informando o modelo diretamente:

```powershell
minerbot continuar --modelo v1_base
```

#### Acompanhando o progresso do workspace

Para listar todas as sessões gravadas, correções DAgger e modelos treinados:

```powershell
minerbot status
```

---

### 3. Validação Offline e Replay Visual

Antes de colocar o bot para controlar o jogo, avalie as métricas do modelo nas sessões de validação:

```powershell
minerbot validar --modelo v1_base
```

A validação do modelo usa sessões inteiras reservadas no primeiro treino. Elas
ficam registradas no estado do modelo e são reutilizadas nos retreinos, para
comparar versões no mesmo conjunto. O relatório mostra resultados por sessão e
range, além da acurácia e do erro médio aproximado do mouse. São necessárias ao
menos duas sessões gravadas para separar treino e validação sem sobreposição.

Para abrir uma janela OpenCV com o **replay visual** comparando as ações reais do jogador (**verde**) contra as previsões da IA (**vermelho**):

```powershell
minerbot validar --modelo v1_base --replay
```

---

### 4. Uso no Jogo e Ciclo DAgger

#### Passo A — Teste seguro em Shadow Mode (`--dry-run`)

Roda toda a inferência em tempo real vendo a tela do Minecraft, mas **sem enviar nenhum clique ou tecla** ao jogo:

```powershell
minerbot jogar --modelo v1_base --dry-run
```

#### Passo B — Execução autônoma no Minecraft

Quando estiver satisfeito com a validação, execute o agente com controle real:

```powershell
minerbot jogar --modelo v1_base
```

**Travas de segurança ativas por padrão:**
- **Kill Switch (`F8`):** Solta todas as teclas imediatamente e encerra o agente.
- **Proteção de Foco (`Alt+Tab`):** Se a janela do Minecraft perder o foco, o agente solta todas as teclas e pausa automaticamente até você voltar ao jogo (para desativar em testes sintéticos, existe a flag `--sem-foco`).

#### Passo C — Correção ao vivo (DAgger) e Retreinamento

Se o bot cometer erros em situações específicas (ficar preso em um bloco, errar a mira ao minerar, etc.), execute com `--corrigir`:

```powershell
minerbot jogar --modelo v1_base --corrigir
```

- Enquanto o bot estiver rodando, **pressione `F9`** para assumir o controle manual: o bot pausa, solta as teclas e grava apenas a sua correção em `workspace/correcoes/`.
- Pressione **`F9`** novamente para finalizar a correção e devolver o controle ao bot.

Depois de coletar correções (ou novas sessões de gravação), faça *fine-tuning* do modelo somando os novos dados:

```powershell
minerbot retreinar --modelo v1_base --novo-nome v2_dagger --epocas 10
```

---

## Resumo dos Comandos

| Comando | Descrição |
| --- | --- |
| `minerbot gravar` | Grava tela + teclado + mouse (20 Hz) sem consumir VRAM (`F6`/`F7`/`F8`). |
| `minerbot iniciar` | Grava uma sessão e inicia o treinamento automaticamente em seguida. |
| `minerbot treinar` | Treina um novo modelo `CNN + GRU` a partir das sessões gravadas. |
| `minerbot retreinar` | Faz *fine-tuning* em um modelo existente somando novas sessões e correções DAgger. |
| `minerbot continuar` | Lista treinos interrompidos e retoma do último checkpoint salvo. |
| `minerbot status` | Exibe tabela com sessões gravadas, correções e modelos treinados. |
| `minerbot validar` | Calcula F1-score/acurácia offline e abre replay visual com `--replay`. |
| `minerbot jogar` | Executa o agente no Minecraft (suporta `--dry-run`, `--corrigir` e `--sem-foco`). |

---

## Estrutura do Workspace Gerado

```text
workspace/
├── sessoes/        # Sessões gravadas (frames.h5 + state.json)
├── correcoes/      # Correções manuais coletadas via F9 (--corrigir)
└── modelos/        # Checkpoints (best_model.pt, last_checkpoint.pt) e state.json
```

---

## Testes Automatizados

Para executar a suíte de testes unitários e de integração do pipeline:

```powershell
pytest -v
```
