# PRD — Monitoramento de estacionamento

**Status:** MVP técnico implementado; validação operacional pendente  
**Data:** 27/12/2026  
**Objetivo:** definir o MVP de um sistema de visão computacional para monitorar vagas e exibir a ocupação em um dashboard.

## 1. Visão do produto

O sistema processa imagens de uma câmera fixa com visão aérea do estacionamento, identifica veículos e informa quais vagas estão livres ou ocupadas. Um dashboard apresenta os totais e a taxa de ocupação enquanto o vídeo é analisado.

O primeiro objetivo é validar o fluxo com vídeo gravado. A integração com câmeras ao vivo poderá ser avaliada depois que o desempenho e a configuração das vagas forem validados.

## 2. Referência e decisões iniciais


A descrição pública do vídeo apresenta análise de filmagem aérea, detecção de carros com um modelo YOLO customizado e um dashboard com contagens e taxa de ocupação. Ela lista Python, OpenCV, Ultralytics YOLO11 e PyTorch. Essas escolhas orientam a proposta técnica; não implicam que o código, pesos ou dados de treinamento do vídeo estejam disponíveis neste projeto.

Há também um vídeo local, `12125602_3840_2160_30fps.mp4`, com aproximadamente 30 segundos, resolução 3840 × 2160 e visão aérea de um estacionamento. Ele será o primeiro material candidato para validar a leitura do vídeo. Ainda é necessário definir e revisar manualmente as vagas e os rótulos de referência antes de usá-lo para medir qualidade.

### Decisões para o MVP

- **Entrada inicial:** um arquivo de vídeo local; não depender de câmera ou serviço externo.
- **Cena:** uma câmera fixa, elevada e com as vagas visíveis.
- **Detecção:** YOLO11 por meio do Ultralytics, com OpenCV para leitura e processamento de frames.
- **Dashboard:** aplicação local com API Flask e frontend web separado; o arquivo `yolo11n.pt` pode ser carregado pelo Ultralytics se ainda não estiver disponível localmente, sem enviar o vídeo para serviços externos.
- **Ocupação:** comparar detecções de veículos com regiões de vagas configuradas para a cena.
- **Configuração:** desenhar e editar retângulos diretamente sobre a pré-visualização, com identificadores sugeridos, coordenadas normalizadas e importação/exportação de polígonos JSON convexos.
- **Painel:** apresentar vagas ocupadas, livres, não determinadas e taxa de ocupação, com atualização durante o processamento.
- **Privacidade:** não identificar pessoas, placas ou veículos; não enviar imagens para serviços externos por padrão.
- **Ambiente inicial:** `.venv` na raiz do projeto com Python 3.13.5 e dependências do MVP declaradas em `requirements.txt`. Compatibilidade funcional foi verificada por testes; desempenho no hardware alvo ainda precisa ser medido.

### Estado da implementação

O MVP local usa `app.py` como ponto de entrada Flask, com a API em `parking_monitor/api/` e a interface independente em `parking_monitor/frontend/`. Ele oferece seleção/envio de vídeo, desenho manual de retângulos na pré-visualização, persistência do mapa, inferência YOLO, sobreposição visual, contagens e controle de início/interrupção. A configuração fica em `data/parking_layout.json` quando salva. Há cobertura unitária da classificação e do processamento amostrado; ainda não foi medido o alvo de 90% em dados anotados e não há mapa de vagas nem pesos customizados incluídos.

## 3. Problema e usuários

Administradores e operadores de estacionamento precisam saber rapidamente quantas vagas estão disponíveis sem contar manualmente a ocupação na imagem.

**Usuários principais**

- Operador que acompanha a ocupação durante a operação.
- Administrador que configura a fonte de vídeo e o mapa de vagas.

## 4. Escopo do MVP

### Incluído

1. Abrir e processar um arquivo de vídeo MP4 local.
2. Detectar veículos nos frames usando um modelo YOLO11 apropriado para a cena.
3. Configurar cada vaga como uma região identificada no frame da câmera.
4. Classificar cada vaga como **livre**, **ocupada** ou **indeterminada** quando não houver evidência suficiente.
5. Exibir no dashboard o total de vagas e a quantidade em cada estado.
6. Calcular a taxa de ocupação como `ocupadas / (ocupadas + livres)`, sem incluir vagas indeterminadas; mostrar “indisponível” se não houver vagas determinadas.
7. Atualizar o painel conforme os frames forem processados e apresentar erros de vídeo ou modelo de forma visível.
8. Permitir encerrar o processamento sem reiniciar a aplicação.

### Fora do escopo inicial

- Conexão com câmeras IP, RTSP ou múltiplas câmeras.
- Barreiras, sensores, pagamento, reservas ou controle de acesso.
- Reconhecimento de placas, identificação de pessoas ou rastreamento de veículos entre sessões.
- Aplicativo móvel, alertas, contas de usuário ou implantação em nuvem.
- Histórico persistente, relatórios operacionais e análises por período.

## 5. Requisitos funcionais

- **RF-01 — Fonte de vídeo:** o operador seleciona um arquivo local compatível; erros de abertura e leitura são apresentados no painel.
- **RF-02 — Mapa de vagas:** cada vaga possui um identificador e uma região associada à perspectiva fixa da câmera. A configuração deve poder ser reutilizada para novos processamentos da mesma cena.
- **RF-03 — Estado da vaga:** o sistema associa detecções de veículos às regiões configuradas e atualiza o estado de cada vaga. Baixa confiança ou falha da fonte não deve ser apresentada como vaga livre.
- **RF-04 — Indicadores:** o dashboard mostra total configurado, ocupadas, livres, indeterminadas e taxa de ocupação, indicando claramente quando não há dados válidos.
- **RF-05 — Inspeção visual:** a imagem processada deve permitir comparar as detecções e os limites das vagas com o vídeo de origem.
- **RF-06 — Controle da sessão:** o operador consegue iniciar e encerrar o processamento e vê se ele está ativo, concluído ou com erro.

## 6. Requisitos não funcionais e qualidade

- Processamento local por padrão; não transmitir vídeo sem consentimento explícito.
- Interface legível em uma tela de computador comum e que se adapte a diferentes tamanhos de janela.
- Separar a lógica de detecção, a configuração das vagas e a apresentação do dashboard para facilitar validação e evolução.
- Medir desempenho e qualidade em frames anotados, incluindo situações com oclusão, sombras e veículos parcialmente dentro de vagas.
- Meta inicial para o piloto: pelo menos **90% de acurácia por vaga** em um conjunto de validação anotado e representativo. A métrica, a amostra e a meta devem ser revistas após uma medição de baseline; esse valor não é uma garantia de desempenho.
- Exibir o horário ou posição do último frame processado para que o usuário reconheça vídeo pausado ou processamento atrasado.

## 7. Critérios de aceite do MVP

1. O vídeo local candidato pode ser aberto e processado do início ao fim sem exigir uma câmera conectada.
2. Para uma configuração de vagas revisada manualmente, cada vaga recebe um dos três estados definidos e pode ser inspecionada sobre o frame.
3. Os totais do dashboard correspondem aos estados exibidos; a taxa segue a fórmula definida e não trata vagas indeterminadas como livres.
4. Falhas de arquivo, modelo ou processamento são visíveis e não produzem contagens apresentadas como válidas.
5. A qualidade é medida em amostra anotada que não tenha sido usada para ajustar a configuração, com acurácia por vaga reportada e comparada à meta do piloto.

## 8. Premissas, riscos e questões em aberto

- O vídeo local parece adequado para um protótipo por ter vista aérea, mas a visibilidade e a estabilidade das vagas precisam ser confirmadas em mais de um trecho.
- Ainda não há pesos YOLO, conjunto de treinamento anotado, configuração de vagas nem medições de acurácia neste projeto.
- O desempenho depende de perspectiva, iluminação, oclusões, resolução de processamento e hardware. Se o modelo precisar de treinamento customizado, será necessário obter e rotular dados representativos.
- Antes de escolher a forma final do dashboard e empacotar as dependências, validar compatibilidade de Python 3.13.5, PyTorch, Ultralytics e OpenCV no ambiente alvo.
- Decidir depois do protótipo se a configuração das vagas será feita por interface ou por arquivo, e quais fontes de câmera serão necessárias.

## 9. Próximas etapas

1. Revisar visualmente o vídeo em vários trechos e configurar/anotar as vagas.
2. Executar o dashboard no hardware alvo e ajustar o intervalo de frames e os pesos conforme necessário.
3. Medir baseline em frames anotados e ajustar modelo, limiares e meta de qualidade.
4. Avaliar vídeo ao vivo e histórico somente depois de validar o MVP em vídeo gravado.
