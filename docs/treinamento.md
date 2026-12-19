# Treinamento de modelos

Este guia cobre a preparação dos dados, o treino de um modelo novo e a retomada ou continuação do treino.

## Fluxo padrão

1. **Confira a cobertura das sessões por range.** O range é identificado pelo sufixo `_inicio_fim` no nome (por exemplo, `mina_ferro_0_50`):

   ```powershell
   minerbot cobertura
   ```

2. **Grave os dados que faltam.** Use nomes com o sufixo do range correspondente. Grave variações representativas que surgirem durante as subidas; não é necessário prever ou registrar cada evento aleatório separadamente. Repita `minerbot cobertura` para conferir a distribuição. O comando informa a cobertura, mas não balanceia os dados.

3. **Treine o modelo.** São necessárias pelo menos duas sessões gravadas, para separar treino e validação por sessão:

   ```powershell
   minerbot treinar --nome v1_base --epocas 20 --batch-size 16
   ```

Para desligar o computador automaticamente quando o treinamento terminar com sucesso, passe `--shutdown true`:

```powershell
minerbot treinar --nome v1_base --epocas 20 --shutdown true
```

Essa opção também está disponível em `iniciar`, `retreinar` e `continuar`. Por padrão, o desligamento fica desativado. No Windows, o desligamento é iniciado imediatamente após a conclusão; salve qualquer outro trabalho antes de ativar a opção.

4. **Siga o guia de [validação e correções](validacao.md)** para avaliar o modelo offline, testar no Minecraft e coletar correções, se necessário.

## Opções de treino

- `--nome`, `-n`: nome do experimento (se omitido, solicitado interativamente).
- `--epocas`, `-e`: épocas máximas (padrão `20`).
- `--batch-size`, `-b`: tamanho do batch (padrão `16`).
- `--backbone`: arquitetura visual `timm` (padrão `resnet18`).
- `--peso-correcao`: peso de amostragem das janelas de correção DAgger (padrão `4.0`), disponível em `treinar` e `retreinar`.
- `--lr`: taxa de aprendizado inicial (padrão `3e-4`).
- `--paciencia`: épocas sem melhora da perda de validação antes de parar (padrão `5`).

O treino usa janelas de 16 frames (0,8 s) e divide sessões inteiras em treino e validação (80%/20%), evitando que frames de uma sessão apareçam nos dois conjuntos. Cada modelo novo recebe um split próprio e reproduzível, derivado da seed e do nome do modelo. O split fica fixo ao retomar ou retreinar esse modelo. O melhor checkpoint é escolhido pela perda de validação. Com `--paciencia`, o treino pode parar antes do limite de épocas; esse contador também é preservado na retomada.

Consulte [Dados e estado do modelo](dados-do-modelo.md) para detalhes dos checkpoints e do `state.json`.

## Retomar um treino interrompido

Para listar treinos pendentes e retomar interativamente:

```powershell
minerbot continuar
```

Ou indique o modelo:

```powershell
minerbot continuar --modelo v1_base
```

A retomada restaura época, pesos, otimizador, scheduler e scaler salvos no último checkpoint.

## Retreinar com novos dados

Depois de coletar sessões adicionais ou correções DAgger, faça fine-tuning e salve como outro modelo:

```powershell
minerbot retreinar --modelo v1_base --novo-nome v2_dagger --epocas 10
```

O modelo pai serve como inicialização dos pesos. O novo modelo registra seu próprio estado e seus próprios conjuntos de treino e validação.

As sessões gravadas novas entram com peso de amostragem convencional (`1.0`), como as demais sessões normais. Somente as sessões de correção DAgger recebem o peso definido por `--peso-correcao` (padrão `4.0`), ou seja, suas janelas têm quatro vezes a chance de serem amostradas em relação às janelas normais. Sessões reservadas para validação não participam do ajuste dos pesos.
