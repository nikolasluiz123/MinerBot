# 02 — Treinamento de modelos

Este guia cobre o treino de um modelo novo, seus parâmetros, retomada e fine-tuning.

## Fluxo padrão

1. Confira as sessões e a cobertura dos ranges. O range é inferido do sufixo `_inicio_fim`, como `mina_ferro_0_50`:

   ```powershell
   minerbot sessions coverage
   ```

2. Grave sessões representativas que faltam (consulte [01 — Gravação](01-gravacao.md)). O comando de cobertura informa a distribuição, mas não balanceia os dados.
3. Treine um modelo. São necessárias ao menos duas sessões para separar treino e validação por sessão:

   ```powershell
   minerbot train --name v1_base --epochs 20 --batch-size 16
   ```

Para restringir as sessões disponíveis ao treino, passe os nomes separados por ponto e vírgula em `--sessions`. O algoritmo continua escolhendo quais sessões selecionadas ficam em treino e validação:

```powershell
minerbot train --name v1_base --sessions "mina_ferro_0_50;mina_ouro_0_50"
```

O nome pode ser de uma sessão gravada ou de uma correção DAgger. Se houver nomes iguais, use o identificador completo, como `sessao:ajuste` ou `correcao:ajuste`. Uma sessão não encontrada ou ambígua gera erro antes de iniciar o treino. A mesma opção está disponível em `finetune`.

Para renomear sessões já referenciadas por modelos, use `minerbot sessions rename "nome_antigo=nome_novo"`. O comando atualiza os identificadores dos datasets nos estados dos modelos; veja [04 — Dados e workspace](04-dados-e-workspace.md#renomear-sessões).

O desligamento automático continua disponível em `train`, `workflow`, `finetune` e `resume`. Em qualquer um desses comandos, passe `--shutdown` para solicitar que o Windows desligue imediatamente (`shutdown /s /t 0`) quando o treino terminar com estado `TRAINED`. Se o treino falhar ou terminar em outro estado, o comando não é executado. Sem a opção, o computador permanece ligado; `--no-shutdown` também pode ser usado explicitamente.

Exemplos:

```powershell
minerbot train --name v1_base --shutdown
minerbot workflow --session-name mina_noite --model-name v1_noite --shutdown
minerbot finetune --model v1_base --name v2_dagger --shutdown
minerbot resume --model v1_base --shutdown
```

## Opções e divisão dos dados

| Opção | Significado | Padrão |
| --- | --- | --- |
| `--name`, `-n` | Nome do modelo/experimento. | Interativo se omitido |
| `--epochs`, `-e` | Número máximo de épocas. | `20` (`10` em `finetune`) |
| `--batch-size`, `-b` | Tamanho do batch (`train`). | `16` |
| `--backbone` | Backbone visual `timm`. | `resnet18` |
| `--lr` | Taxa de aprendizado inicial. | `3e-4` (`1e-4` em fine-tuning) |
| `--patience` | Épocas sem melhora da validação antes de parar. | `5` |
| `--correction-weight` | Peso das janelas DAgger em `train`/`finetune`. | `4.0` |
| `--sessions` | Restringe as sessões elegíveis; nomes separados por `;` (`train`/`finetune`). | Todas |

O treino usa janelas de 16 frames (0,8 s) e divide sessões inteiras em treino e validação (80%/20%), para que frames da mesma sessão não apareçam nos dois conjuntos. Cada modelo novo recebe um split reproduzível derivado da seed e do nome. O split é mantido ao retomar ou fazer fine-tuning. O melhor checkpoint é escolhido pela perda de validação; `--patience` permite parar antes do limite.

O peso de correção afeta a amostragem de janelas DAgger, não sessões normais. A explicação e o exemplo completo ficam em [03 — Validação e execução](03-validacao-e-execucao.md#4-correcoes-dagger).

## Retomar um treino interrompido

Liste treinos pendentes e escolha interativamente, ou indique o modelo:

```powershell
minerbot resume
minerbot resume --model v1_base
```

A retomada restaura época, pesos, otimizador, scheduler e scaler salvos no último checkpoint. Consulte [04 — Dados e workspace](04-dados-e-workspace.md) para detalhes dos arquivos.

## Fine-tuning com dados novos

Após gravar sessões adicionais ou coletar correções DAgger, inicialize um novo modelo a partir de `v1_base`:

```powershell
minerbot finetune --model v1_base --name v2_dagger --epochs 10
```

O modelo pai inicializa os pesos; o destino registra estado, checkpoints e seu próprio split. Use um nome de destino novo para preservar modelos existentes. É possível continuar usando `v1_base` enquanto `v2_dagger` treina, embora o uso simultâneo compartilhe CPU/GPU e possa reduzir o desempenho.

---

← [01 — Gravação](01-gravacao.md) · Próximo: [03 — Validação e execução](03-validacao-e-execucao.md) →
