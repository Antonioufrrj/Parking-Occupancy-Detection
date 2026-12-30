# Monitoramento de estacionamento

Aplicação local com API Flask e frontend web separado para analisar vídeos de estacionamento com YOLO, configurar regiões de vagas e acompanhar a ocupação.

## Requisitos

- Python 3.13 (a `.venv` atual usa 3.13.5).
- Dependências listadas em `requirements.txt`.
- O modelo padrão `yolo11n.pt` é carregado pelo Ultralytics; também é possível informar um arquivo `.pt` local ou enviar pesos próprios pelo painel.
- `yolo11n.pt` é um modelo COCO genérico. Em imagens aéreas, ele pode não detectar veículos pequenos; para uso real, valide os resultados e prefira pesos treinados para a câmera/estacionamento.
- A inferência analisa o frame inteiro em `imgsz=640`, com confiança mínima padrão de `0.50`, seguindo os parâmetros do notebook.
- O vídeo é processado em segundo plano, com atualização progressiva. Por padrão, analisa todos os frames e descarta frames atrasados para não deixar o processamento acumular atraso. Aumente o intervalo de frames se o computador não acompanhar a reprodução.

## Instalação e execução no Windows

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe app.py
```

Abra `http://127.0.0.1:5058` no navegador. O backend expõe a API em `/api/` e serve o cliente estático. Os vídeos são processados localmente; o modelo só busca pesos da internet se o arquivo solicitado não estiver disponível.

## Estrutura

- `app.py`: ponto de entrada do servidor Flask.
- `parking_monitor/api/`: fábrica da aplicação, rotas REST, armazenamento do mapa e gerenciamento de tarefas de vídeo.
- `parking_monitor/frontend/`: template HTML, CSS e JavaScript do cliente.
- `parking_monitor/geometry.py`, `canvas.py` e `video.py`: lógica de domínio reutilizável sem dependência da interface.
- `data/parking_layout.json`: configuração persistida das vagas.

## API principal

- `GET /api/health`: estado do serviço.
- `GET` e `PUT /api/layout`: ler e salvar o mapa de vagas.
- `POST /api/layout/edit`: aplicar ações do editor de retângulos.
- `POST /api/videos`: carregar o vídeo de exemplo (`{"source":"sample"}`) ou enviar `multipart/form-data` com o campo `video`.
- `GET /api/videos/<video_id>/preview`: pré-visualização do vídeo.
- `POST /api/models/check`: verificar pesos YOLO por caminho ou upload `.pt`.
- `POST /api/jobs`: iniciar monitoramento.
- `GET /api/jobs/<job_id>` e `GET /api/jobs/<job_id>/frame`: acompanhar métricas e frame mais recente.
- `POST /api/jobs/<job_id>/stop`: solicitar encerramento.

## Como usar

1. Escolha o vídeo de exemplo ou envie um arquivo local e carregue a prévia.
2. Arraste sobre a imagem para desenhar um retângulo em cada vaga. Para duplicar uma vaga, selecione-a no canvas e use **Copiar vaga** e **Colar vaga** (ou `Ctrl+C` e `Ctrl+V`); a cópia é posicionada ao lado e recebe um identificador automaticamente. Os identificadores podem ser editados na lista abaixo do canvas.
3. Após cada marcação válida, o app cria/atualiza `data/parking_layout.json` automaticamente. Também é possível selecionar **Salvar mapa em JSON** para salvar explicitamente.
4. Use **Limpar todas as vagas** para apagar o mapa atual. Também é possível baixar ou importar uma configuração JSON.
5. Use **Carregar/verificar modelo** para confirmar que os pesos carregam como um modelo de detecção. O processamento também carrega o modelo automaticamente se ainda não estiver em cache.
6. Na aba **Monitoramento**, ajuste os IDs das classes, o limiar de confiança para marcar vagas ocupadas, a confiança mínima das caixas e o intervalo de amostragem. Desmarque **Mostrar caixas de detecção dos veículos** para ocultar as caixas sem interromper a análise da ocupação. Por padrão, o app usa confiança `0.50`, `imgsz=640` e processa um frame por vez, como no notebook. O vídeo é processado em segundo plano; se a inferência atrasar, frames intermediários são pulados para manter o monitoramento próximo do tempo real.
7. Caixas abaixo da confiança mínima ficam ocultas no vídeo. Vagas ocupadas recebem preenchimento vermelho translúcido e vagas livres, verde translúcido. Os rótulos de vagas e de confiança dos carros são pequenos e ficam dentro das caixas quando há espaço. Caixas que cobrem pelo menos 70% da área da menor caixa são tratadas como duplicadas, mantendo-se a detecção de maior confiança. Separadamente, uma detecção só marca uma vaga como ocupada quando alcança o limiar de ocupação (padrão 0,10). Se não houver detecções consecutivas, confira os pesos e os limiares. Use **Encerrar** para interromper.

Durante o monitoramento, cada frame é alinhado digitalmente à imagem de prévia usada para marcar as vagas (por padrão, aos 5 segundos do vídeo). Isso compensa pequenos deslocamentos e rotações da câmera para manter as marcações sobre as vagas; movimentos grandes ou mudanças de enquadramento ainda podem exigir remarcar as vagas.

Para criar uma cópia estabilizada do vídeo sem iniciar o monitoramento, execute na pasta do projeto:

```powershell
& .\.venv\Scripts\python.exe fixar_video.py .\12125602_3840_2160_30fps.mp4
```

O script cria `12125602_3840_2160_30fps_estabilizado.mp4`, alinhando os frames ao enquadramento de 5 segundos. Para escolher outro arquivo de saída ou referência, use `-o .\saida.mp4` ou `--reference-seconds 10`. O arquivo original não é alterado. O vídeo de saída não inclui áudio.

As marcações são convertidas para coordenadas normalizadas da imagem: `(0, 0)` é o canto superior esquerdo e `(1, 1)` o inferior direito. O formato salvo é:

```json
{
  "spots": [
    {
      "id": "A1",
      "polygon": [[0.1, 0.2], [0.2, 0.2], [0.2, 0.3], [0.1, 0.3]]
    }
  ]
}
```

Cada vaga aceita um polígono convexo com pelo menos três vértices e identificador único. O canvas cria retângulos alinhados à imagem; polígonos personalizados também podem ser importados por JSON.

## Validação

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

O detector inicial usa as classes COCO padrão para carro, motocicleta, ônibus e caminhão (2, 3, 5 e 7). Pesos personalizados podem usar IDs diferentes, configuráveis na aba **Monitoramento**. Valide o modelo, o mapa e os limiares para a câmera/estacionamento real.
