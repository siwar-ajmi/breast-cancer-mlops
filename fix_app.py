with open('src/api/app.py', 'r') as f: 
    content = f.read() 
content = content.replace("PREDICTION_COUNT.labels(class=str", "PREDICTION_COUNT.labels(class_label=str") 
content = content.replace("PREDICTION_COUNT = Counter('predictions_total', 'Total predictions', ['class'])", "PREDICTION_COUNT = Counter('predictions_total', 'Total predictions', ['class_label'])") 
with open('src/api/app.py', 'w') as f: 
    f.write(content) 
print('Fichier corrig‚') 
