from flask import Flask, render_template, request, redirect, url_for,send_from_directory,flash
from werkzeug.utils import secure_filename
import pandas as pd                 # Para la manipulación y análisis de los datos
import numpy as np                  # Para crear vectores y matrices n dimensionales
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt     # Para la generación de gráficas a partir de los datos
from apyori import apriori          # Para apriori
import seaborn as sns               # Para la visualización de datos basado en matplotlib
from scipy.spatial.distance import cdist    # Para el cálculo de distancias
from scipy.spatial import distance
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import scipy.cluster.hierarchy as shc
from sklearn.cluster import AgglomerativeClustering,KMeans
from sklearn.metrics import pairwise_distances_argmin_min,mean_squared_error,mean_absolute_error,r2_score,classification_report,confusion_matrix,accuracy_score,RocCurveDisplay,roc_curve,auc
from kneed import KneeLocator
from sklearn import model_selection,linear_model
from tabulate import tabulate
from sklearn.tree import DecisionTreeRegressor,plot_tree,export_text,DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from sklearn.preprocessing import label_binarize
import io
import base64

ALLOWED_EXTENSIONS = set(["csv"])
img = io.BytesIO()
plot_url = base64.b64encode(img.getvalue()).decode()
grafica=False

def allowed_file(filename):

    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

app = Flask(__name__)

# Settings
app.secret_key = 'mysecretkey'

@app.route("/", methods={"GET","POST"})
def index():
    return render_template("index.html")

@app.route("/apriori", methods=["GET", "POST"])
def impleapriori():
    global NewDatos,Tabla,imagen
    Datos=0
    if request.method == "POST":
        if not "file" in request.files:
            return "No file part in the form."
        f = request.files["file"]
        if f.filename == "":
            flash('No se selecciono un archivo')
            return redirect(url_for('impleapriori'))
        if f and allowed_file(f.filename):
            filename = secure_filename(f.filename)
            if request.form.get('Encabezado') == 'on':
                Datos = pd.read_csv(f,header=None)
            else:
                Datos = pd.read_csv(f)
            NewDatos=Datos.select_dtypes(include=['object'])
            #Se incluyen todas las transacciones en una sola lista
            Transacciones = NewDatos.values.reshape(-1).tolist() #-1 significa 'dimensión desconocida'

            #Se crea una matriz (dataframe) usando la lista y se incluye una columna 'Frecuencia'
            Lista = pd.DataFrame(Transacciones)
            Lista['Frecuencia'] = 1

            #Se agrupa los elementos
            Lista = Lista.groupby(by=[0], as_index=False).count().sort_values(by=['Frecuencia'], ascending=True) #Conteo
            Lista['Porcentaje'] = (Lista['Frecuencia'] / Lista['Frecuencia'].sum()) #Porcentaje
            Lista = Lista.rename(columns={0 : 'Item'})
            # Se genera un gráfico de barras
            plt.figure(figsize=(16,20), dpi=300)
            plt.ylabel('Item')
            plt.xlabel('Frecuencia')
            try:
                plt.barh(Lista['Item'], width=Lista['Frecuencia'], color='blue')
            except:
                flash('Revisa que tu archivo sea de tipo transaccional')
                return(render_template('apriori.html'))
            try:
                Tabla=Datos.head(100).to_html(classes='table table-striped centrada')
            except:
                Tabla=Datos.to_html(classes='table table-striped centrada')
            plt.savefig(img, format='png')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            imagen={ 'imagen': plot_url }
            return render_template("apriori.html",grafica=True,imagen=imagen,Tabla=Tabla)
        flash('Archivo no permitido')
        return redirect(url_for('impleapriori'))
    return render_template("apriori.html")

@app.route("/apriori/", methods=["GET", "POST"])
def parametrosAp():
    if request.method == "POST":
        #Se crea una lista de listas a partir del dataframe y se remueven los 'NaN'
        #level=0 especifica desde el primer índice
        Lista = NewDatos.stack().groupby(level=0).apply(list).tolist()
        soporte=request.form['Soporte']
        confianza=request.form['Confianza']
        elevacion=request.form['Elevación']
        Reglas = apriori(Lista,min_support = float(soporte), min_confidence = float(confianza), min_lift = float(elevacion))
        Resultados = list(Reglas)
        numR=len(Resultados) #Total de reglas encontradas
        Soporte=[]
        Confianza=[]
        Elevacion=[]
        Rules=[]
        for item in Resultados:
            #El primer índice de la lista
            Emparejar = item[0]
            items = [x for x in Emparejar]
            Rules.append(str(list(item[0])))
            #El segundo índice de la lista
            Soporte.append(item[1])

            #El tercer índice de la lista
            Confianza.append(item[2][0][2])
            Elevacion.append(item[2][0][3])
        dats={'Soporte':Soporte,'Confianza':Confianza,'Elevación':Elevacion}
        df=pd.DataFrame(dats,index=Rules,columns=['Confianza','Elevación','Soporte'])
        df.index.name='Regla'
        Tabla2=df.to_html(classes='table table-striped centrada',table_id="tabla")
        indi=df.index
        reglas=grafica=True
        return render_template("apriori.html",grafica=grafica,Tabla=Tabla,Resultados=Resultados
                               ,reglas=reglas,imagen=imagen,numR=numR,Tabla2=Tabla2,indi=indi,
                               soporte=soporte,confianza=confianza,elevacion=elevacion)
    flash('Parámetros invalidos')
    return redirect(url_for('parametrosAp'))

#metricas de distancia
@app.route("/distancias", methods=["GET", "POST"])
def impledist():
    global Datos,Tabla,NewTabla,NewDatos,indi
    if request.method == "POST":
        if not "file" in request.files:
            return "No file part in the form."
        f = request.files["file"]
        if f.filename == "":
            flash('No se selecciono un archivo')
            return redirect(url_for('impledist'))
        if f and allowed_file(f.filename):
            filename = secure_filename(f.filename)
            if request.form.get('Encabezado') == 'on':
                Datos = pd.read_csv(f,header=None)
            else:
                Datos = pd.read_csv(f)
            NewDato=Datos.dropna(axis=1)
            NewDatos=NewDato.select_dtypes(include=['number'])
            if(len(NewDatos.columns)==0):
                flash('Revisa que tu archivo tenga datos numéricos o al menos 2 caracteristicas')
                return(render_template("distancias.html"))
            try:
                Tabla=Datos.head(100).to_html(classes='table table-striped centrada')
            except:
                Tabla=Datos.to_html(classes='table table-striped centrada')
            indi=NewDatos.index
            try:
                NewTabla=NewDatos.head(100).to_html(classes='table table-striped centrada')
            except:
                NewTabla=NewDatos.to_html(classes='table table-striped centrada')
            return render_template("distancias.html",Tabla=Tabla,NewTabla=NewTabla,Types=True,
                                   indi=indi)
        flash('Archivo no permitido')
        return redirect(url_for('impledist'))
    return render_template("distancias.html")

@app.route("/distancias/", methods=["GET", "POST"])
def estandar():
    if request.method == "POST":
        es=int(request.form.get('esc'))
        met=request.form.get('metrica')
        ob1=int(request.form.get('objeto1'))
        ob2=int(request.form.get('objeto2'))
        if(es==1):
            Estandar=MinMaxScaler()
        else:
            Estandar=StandardScaler()
        MEst=Estandar.fit_transform(NewDatos)
        Dst = cdist(MEst, MEst, metric=met)
        Objeto1 = MEst[ob1]
        Objeto2 = MEst[ob2]
        if(met=="euclidean"):
            dst = distance.euclidean(Objeto1,Objeto2)
        elif(met=="cityblock"):
            dst = distance.cityblock(Objeto1,Objeto2)
        elif(met=="chebyshev"):
            dst = distance.chebyshev(Objeto1,Objeto2)
        else:
            dst = distance.minkowski(Objeto1,Objeto2)
        MDis = pd.DataFrame(Dst)
        #fila = MDis.iloc[ob1] #era para mostrar solo la fila de la matriz de distancias con el objeto1 que eliga el usuario
                                #pero no me gustó como se veía
        #TablaDis=fila.to_frame().transpose().to_html(classes='table table-striped centrada')
        TablaDis=MDis.to_html(classes='table table-striped centrada')
        return render_template("distancias.html",Tabla=Tabla,NewTabla=NewTabla,TablaDis=TablaDis
                               ,Types=True,CDis=True,dst=dst,ob1=ob1,ob2=ob2,indi=indi,met=met
                               ,es=es)
    flash('Parámetros invalidos')
    return redirect(url_for('estandar'))

#cluster
@app.route("/cluster", methods=["GET", "POST"])
def implecluster():
    global Datos,Tabla,NewDatos,CorrDatos,Col,imagen
    if request.method == "POST":
        if not "file" in request.files:
            return "No file part in the form."
        f = request.files["file"]
        if f.filename == "":
            flash('No se selecciono un archivo')
            return redirect(url_for('implecluster'))
        if f and allowed_file(f.filename):
            filename = secure_filename(f.filename)
            if request.form.get('Encabezado') == 'on':
                Datos = pd.read_csv(f,header=None)
            else:
                Datos = pd.read_csv(f)
            NewDato=Datos.dropna(axis=1)
            NewDatos=NewDato.select_dtypes(include=['number'])
            if(len(NewDatos.columns)==0 or len(NewDatos.columns)<2):
                flash('Revisa que tu archivo tenga datos numéricos o al menos 2 caracteristicas')
                return(render_template("clusters.html"))
            try:
                Tabla=Datos.head(100).to_html(classes='table table-striped centrada')
            except:
                Tabla=Datos.to_html(classes='table table-striped centrada')
            CorrDatos = NewDatos.corr(method='pearson')
            plt.figure(figsize=(14,10))
            MatrizInf = np.triu(CorrDatos)
            sns.heatmap(CorrDatos, cmap='RdBu_r', annot=True, mask=MatrizInf)
            plt.savefig(img, format='png')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            imagen={ 'imagen': plot_url }
            Col=NewDatos.columns
            return render_template("clusters.html",Tabla=Tabla,imagen=imagen
                               ,Col=Col,Data=True)
        flash('Archivo no permitido')
        return redirect(url_for('implecluster'))
    return render_template("clusters.html")

@app.route("/cluster/", methods=["GET", "POST"])
def clasifica():
    global cl,es,met,sel,name,MatrizVariables,MNorm,imagen2,liscolores,reco
    if request.method == "POST":
        sel=request.form.getlist('sel[]')
        es=int(request.form.get('esc'))
        met=request.form.get('metrica')
        cl=int(request.form.get('clus'))
        name=request.form.get('titulo')
        MatrizVariables = np.array(NewDatos[sel])
        if(es==1):
            Estandar=MinMaxScaler()
        else:
            Estandar=StandardScaler()
        MNorm = Estandar.fit_transform(MatrizVariables)
        if(cl==1):
            plt.figure(figsize=(10, 7))
            plt.title(name)#Pedirla?
            plt.xlabel('Observaciones')
            plt.ylabel('Distancia')
            Arbol = shc.dendrogram(shc.linkage(MNorm, method='complete', metric=met))
            plt.savefig(img, format='png')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            imagen2={ 'imagen2': plot_url }
            reco=0
            liscolores=[]
        else:
            SSE = []
            for i in range(2, 12):
                km = KMeans(n_clusters=i, random_state=0)
                km.fit(MNorm)
                SSE.append(km.inertia_)
            plt.figure(figsize=(10, 7))
            plt.plot(range(2, 12), SSE, marker='o')
            plt.xlabel('Cantidad de clusters *k*')
            plt.ylabel('SSE')
            plt.title('Elbow Method')
            plt.savefig(img, format='png')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            imagen2={ 'imagen2': plot_url }
            kl = KneeLocator(range(2, 12), SSE, curve="convex", direction="decreasing")
            reco=kl.elbow
            import matplotlib
            liscolores=[]
            for cname,hex in matplotlib.colors.cnames.items():
                liscolores.append(cname)
        return render_template("clusters.html",Tabla=Tabla,imagen=imagen,imagen2=imagen2
                               ,reco=reco,Col=Col,Data=True,grafica=True,cl=cl,liscolores=liscolores
                               ,sel=sel,es=es,met=met,name=name)
    flash('Parámetros invalidos')
    return redirect(url_for('clasifica'))

@app.route("/cluster/~", methods=["GET", "POST"])
def etiqueta():
    global colores
    if request.method == "POST":
        num=int(request.form.get('Numero'))
        if(cl==1):
            try:
                MC = AgglomerativeClustering(n_clusters=num, linkage='complete', metric=met)
            except:
                MC = AgglomerativeClustering(n_clusters=num, linkage='complete', affinity=met)
            MC.fit_predict(MNorm)
            Datos['clusterH'] = MC.labels_
            Tabla2=pd.DataFrame(Datos.groupby(['clusterH'])['clusterH'].count()).to_html(classes='table table-striped centrada')
            Datos[Datos.clusterH == 0]
            Tabla3=Datos.to_html(classes='table table-striped centrada')
            CentroidesH = Datos.groupby(['clusterH'])[sel].mean()
            Tabla4=CentroidesH.to_html(classes='table table-striped centrada')
            plt.figure(figsize=(10, 7))
            plt.scatter(MNorm[:,0], MNorm[:,1], c=MC.labels_)
            plt.grid()
            plt.savefig(img, format='png')
            img.seek(0)
            colores=0
            plot_url = base64.b64encode(img.getvalue()).decode()
            imagen3={ 'imagen3': plot_url }
        else:
            MC = KMeans(n_clusters=num, random_state=0).fit(MNorm)
            MC.predict(MNorm)
            Datos['clusterP'] = MC.labels_
            Tabla2=pd.DataFrame(Datos.groupby(['clusterP'])['clusterP'].count()).to_html(classes='table table-striped centrada')
            Tabla3=Datos.to_html(classes='table table-striped centrada')
            Datos[Datos.clusterP == 0]
            CentroidesP = Datos.groupby(['clusterP'])[sel].mean()
            Tabla4=CentroidesP.to_html(classes='table table-striped centrada')
            #pendiente grafica 3d de colores
            plt.rcParams['figure.figsize'] = (10, 7)
            plt.style.use('ggplot')
            color=request.form.getlist('colores')
            colores=[]
            if(len(color)>num):
                i=0
                for x in color:
                    if i == num:
                        break
                    else:
                        colores.append(x)
                        i=i+1
            else:
                colores=color
            asignar=[]
            for row in MC.labels_:
                asignar.append(colores[row])
            fig = plt.figure()
            ax = plt.subplot(111, projection="3d")
            ax.scatter(MNorm[:, 0],
            MNorm[:, 1],
            MNorm[:, 2], marker='o', c=asignar, s=60)
            ax.scatter(MC.cluster_centers_[:, 0],
            MC.cluster_centers_[:, 1],
            MC.cluster_centers_[:, 2], marker='o', c=colores, s=1000)
            plt.savefig(img, format='png')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            imagen3={ 'imagen3': plot_url }
        return render_template("clusters.html",Tabla=Tabla,Tabla2=Tabla2,Tabla3=Tabla3,Tabla4=Tabla4
                               ,imagen=imagen,imagen2=imagen2,imagen3=imagen3,Col=Col,reco=reco
                               ,Data=True,grafica=True,cl=cl,Num=True,liscolores=liscolores,num=num,
                               sel=sel,es=es,met=met,name=name,colores=colores)
    flash('Parámetros invalidos')
    return redirect(url_for('etiqueta'))

#regresión
@app.route("/regresion", methods=["GET", "POST"])
def regre():
    global Datos,Tabla,imagen,NewDatos,Col,Col2
    Datos=0
    if request.method == "POST":
        if not "file" in request.files:
            return "No file part in the form."
        f = request.files["file"]
        if f.filename == "":
            flash('No se selecciono un archivo')
            return redirect(url_for('regre'))
        if f and allowed_file(f.filename):
            filename = secure_filename(f.filename)
            if request.form.get('Encabezado') == 'on':
                Datos = pd.read_csv(f,header=None)
            else:
                Datos = pd.read_csv(f)
            NewDato=Datos.dropna(axis=1)
            NewDatos=NewDato.select_dtypes(include=['number'])
            if(len(NewDatos.columns)==0 or len(NewDatos.columns)<2):
                flash('Revisa que tu archivo tenga datos numéricos o al menos 2 caracteristicas')
                return(render_template("regresion.html"))
            try:
                Tabla=Datos.head(100).to_html(classes='table table-striped centrada')
            except:
                Tabla=Datos.to_html(classes='table table-striped centrada')
            CorrDatos = NewDatos.corr(method='pearson')
            plt.figure(figsize=(14,10))
            MatrizInf = np.triu(CorrDatos)
            sns.heatmap(CorrDatos, cmap='RdBu_r', annot=True, mask=MatrizInf)
            plt.savefig(img, format='png')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            imagen={ 'imagen': plot_url }
            Col=NewDatos.columns
            Col2=Datos.columns
            return render_template("regresion.html",Tabla=Tabla,imagen=imagen
                               ,Col=Col,Data=True,Col2=Col2)
        flash('Archivo no permitido')
        return redirect(url_for('regre'))
    return render_template("regresion.html")

@app.route("/regresion/", methods=["GET", "POST"])
def etiquetar():
    global met,sel,eti,porcentaje,Cambios,score,imagen2,ClasificacionRL,Tabla2,reporte,Cambio
    if request.method == "POST":
        sel=request.form.getlist('sel[]')
        eti=request.form.get('etiqueta')
        porcentaje=request.form.get('porcentaje')
        if(Datos[eti].dtype==object):
            Diferentes=Datos[eti].unique()
            i=0
            reemplazos={}
            Cambios=""
            for x in Diferentes:
                clave=str(x)
                reemplazos[clave]=i
                if(i==len(Diferentes)-1):
                    Cambios=Cambios+str(x)+" -> "+str(i)
                else:
                    Cambios=Cambios+str(x)+" -> "+str(i)+", "
                i=i+1
            NewDatos=Datos.replace(reemplazos)
            Cambio=True
        else:
            NewDatos=Datos
            Cambio=False
            Cambios=0
        X=np.array(NewDatos[sel])
        Y = np.array(NewDatos[[eti]])
        X_train, X_validation, Y_train, Y_validation = model_selection.train_test_split(X, Y, 
                                                                test_size = int(porcentaje)/100, 
                                                                random_state = 0,
                                                                shuffle = True)
        ClasificacionRL = linear_model.LogisticRegression()
        ClasificacionRL.fit(X_train, Y_train)
        Y_ClasificacionRL = ClasificacionRL.predict(X_validation)
        #Se calcula la exactitud promedio de la validación
        score=accuracy_score(Y_validation, Y_ClasificacionRL)#dar este dato (exactitud del modelo)
        ModeloClasificacion = ClasificacionRL.predict(X_validation)
        Matriz_Clasificacion = pd.crosstab(Y_validation.ravel(), 
                                   ModeloClasificacion, 
                                   rownames=['Reales'], 
                                   colnames=['Clasificación'])
        Tabla2=Matriz_Clasificacion.to_html(classes='table table-striped centrada')#mostrar
        reporte = classification_report(Y_validation, Y_ClasificacionRL)
        if(len(Datos[eti].unique())>2):
            y_score = ClasificacionRL.predict_proba(X_validation)
            y_test_bin = label_binarize(Y_validation, classes=np.sort(Datos[eti].unique()))
            n_classes = y_test_bin.shape[1]
            fpr = dict()
            tpr = dict()
            plt.figure()
            roc_auc = dict()
            for i in range(n_classes):
                fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
                plt.plot(fpr[i], tpr[i], color='darkorange', lw=2)
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Rendimiento')
            plt.savefig(img, format='png')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            imagen2={ 'imagen2': plot_url }
        else:
            RocCurveDisplay.from_estimator(ClasificacionRL, X_validation, Y_validation)
            plt.savefig(img, format='png')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            imagen2={ 'imagen2': plot_url }
        return render_template("regresion.html",Tabla=Tabla,imagen=imagen
                               ,Col=Col,Col2=Col2,Data=True,Modelo=True,Cambio=Cambio
                               ,sel=sel,eti=eti,Cambios=Cambios,porcentaje=porcentaje,
                               score=score,Tabla2=Tabla2,reporte=reporte,imagen2=imagen2)
    flash('Parámetros invalidos')
    return redirect(url_for('etiquetar'))

@app.route("/regresion/test", methods=["GET", "POST"])
def pronostico():
    if request.method == "POST":
        nuevos=[]
        q={}
        i=0
        for x in sel:
            a=str(i)
            q[x]=[float(request.form.get(a))]
            nuevos.append(float(request.form.get(a)))
            i=i+1
        test = pd.DataFrame(q)
        pr=ClasificacionRL.predict(test)
        return render_template("regresion.html",Tabla=Tabla,imagen=imagen
                               ,Col=Col,Col2=Col2,Data=True,Modelo=True,Cambio=Cambio
                               ,sel=sel,eti=eti,Cambios=Cambios,porcentaje=porcentaje,
                               score=score,Tabla2=Tabla2,reporte=reporte,imagen2=imagen2,pr=pr,
                               nuevos=nuevos,Prueba=True)
    flash('Parámetros invalidos')
    return redirect(url_for('pronostico'))

#arboles y bosques
@app.route("/arboles-bosques", methods={"GET","POST"})
def arBos():
    return render_template("arbybos.html")

@app.route("/arboles-bosques/pronostico", methods=["GET", "POST"])
def arBosP():
    global Datos,Tabla,NewDatos,Col,Col2
    Datos=0
    if request.method == "POST":
        if not "file" in request.files:
            return "No file part in the form."
        f = request.files["file"]
        if f.filename == "":
            flash('No se selecciono un archivo')
            return redirect(url_for('arBosP'))
        if f and allowed_file(f.filename):
            filename = secure_filename(f.filename)
            if request.form.get('Encabezado') == 'on':
                Datos = pd.read_csv(f,header=None)
            else:
                Datos = pd.read_csv(f)
            NewDato=Datos.dropna(axis=1)
            NewDatos=NewDato.select_dtypes(include=['number'])
            if(len(NewDatos.columns)==0 or len(NewDatos.columns)<2):
                flash('Revisa que tu archivo tenga datos numéricos o al menos 2 caracteristicas')
                return(render_template("aybPronostico.html"))
            try:
                Tabla=Datos.head(100).to_html(classes='table table-striped centrada')
            except:
                Tabla=Datos.to_html(classes='table table-striped centrada')
            Col=NewDatos.columns
            Col2=Datos.columns
            return render_template("aybPronostico.html",Tabla=Tabla,Col=Col,Data=True,Col2=Col2)
        flash('Archivo no permitido')
        return redirect(url_for('arBosP'))
    return render_template("aybPronostico.html")

@app.route("/arboles-bosques/pronostico/", methods=["GET", "POST"])
def genModelo():
    global sel,eti,depth,split,arboles,leaf,porcentaje,score,Pronostico,MAE,MSE,RMSE
    global Criterio,Importancia,Reporte,algoritm,Tabla2
    if request.method == "POST":
        algoritm=int(request.form.get('algoritmo'))
        sel=request.form.getlist('sel[]')
        eti=request.form.get('etiqueta')
        depth=request.form.get('max_depth')
        split=request.form.get('min_samples_split')
        leaf=request.form.get('min_samples_leaf')
        arboles=0
        porcentaje=request.form.get('porcentaje')
        X=np.array(Datos[sel])
        Y = np.array(Datos[[eti]])
        X_train, X_test, Y_train, Y_test = model_selection.train_test_split(X, Y, 
                                                                    test_size = int(porcentaje)/100, 
                                                                    random_state = 0, 
                                                                    shuffle = True)
        if(algoritm==1):
            Pronostico = DecisionTreeRegressor(max_depth=int(depth), min_samples_split=int(split), min_samples_leaf=int(leaf), random_state=0)
            Pronostico.fit(X_train, Y_train)
            Y_Pronostico = Pronostico.predict(X_test)
            Criterio = Pronostico.criterion
            Importancia = Pronostico.feature_importances_
            MAE=round(mean_absolute_error(Y_test, Y_Pronostico),ndigits=4)
            MSE=round(mean_squared_error(Y_test, Y_Pronostico),ndigits=4)
            RMSE=round(mean_squared_error(Y_test, Y_Pronostico, squared=False),ndigits=4)   #True devuelve MSE, False devuelve RMSE
            score=round(r2_score(Y_test, Y_Pronostico),ndigits=4)
            Importanc = pd.DataFrame({'Variable': list(Datos[sel]),
                            'Importancia': Pronostico.feature_importances_}).sort_values('Importancia', ascending=False)
            Tabla2=Importanc.to_html(classes="table table-striped centrada")
            Reporte = export_text(Pronostico, feature_names = sel)
        else:
            arboles=request.form.get('arboles')
            Pronostico = RandomForestRegressor(n_estimators=int(arboles), max_depth=int(depth), min_samples_split=int(split), min_samples_leaf=int(leaf), random_state=0)
            Pronostico.fit(X_train, Y_train)
            Y_Pronostico = Pronostico.predict(X_test)
            Criterio = Pronostico.criterion
            Importancia = Pronostico.feature_importances_
            MAE=round(mean_absolute_error(Y_test, Y_Pronostico),ndigits=4)
            MSE=round(mean_squared_error(Y_test, Y_Pronostico),ndigits=4)
            RMSE=round(mean_squared_error(Y_test, Y_Pronostico, squared=False),ndigits=4)   #True devuelve MSE, False devuelve RMSE
            score=round(r2_score(Y_test, Y_Pronostico),ndigits=4)
            Importanc = pd.DataFrame({'Variable': list(Datos[sel]),
                            'Importancia': Pronostico.feature_importances_}).sort_values('Importancia', ascending=False)
            Tabla2=Importanc.to_html(classes="table table-striped centrada")
            Estimador = Pronostico.estimators_[50]
            Reporte = export_text(Estimador, feature_names = sel)
        return render_template("aybPronostico.html",Tabla=Tabla,Col=Col,Col2=Col2,
                               Data=True,Modelo=True,sel=sel,eti=eti,porcentaje=porcentaje,
                               score=score,algoritm=algoritm,arboles=arboles,depth=depth,split=split,
                               leaf=leaf,MAE=MAE,MSE=MSE,RMSE=RMSE,Criterio=Criterio,Importancia=Importancia,
                               Tabla2=Tabla2,Reporte=Reporte)
    flash('Parámetros invalidos')
    return redirect(url_for('genModelo'))

@app.route("/arboles-bosques/pronostico/test", methods=["GET", "POST"])
def genPronostico():
    if request.method == "POST":
        nuevos=[]
        q={}
        i=0
        for x in sel:
            a=str(i)
            q[x]=[float(request.form.get(a))]
            nuevos.append(float(request.form.get(a)))
            i=i+1
        test = pd.DataFrame(q)
        pr=Pronostico.predict(test)
        return render_template("aybPronostico.html",Tabla=Tabla,Col=Col,Col2=Col2,
                               Data=True,Modelo=True,sel=sel,eti=eti,porcentaje=porcentaje,
                               score=score,algoritm=algoritm,arboles=arboles,depth=depth,split=split,
                               leaf=leaf,MAE=MAE,MSE=MSE,RMSE=RMSE,Criterio=Criterio,Importancia=Importancia,
                               Tabla2=Tabla2,Reporte=Reporte,pr=pr,nuevos=nuevos,Prueba=True)
    flash('Parámetros invalidos')
    return redirect(url_for('genPronostico'))

#arboles y bosques, clasificación
@app.route("/arboles-bosques/clasificacion", methods=["GET", "POST"])
def arBosC():
    global Datos,Tabla,imagen,NewDatos,Col,Col2
    Datos=0
    if request.method == "POST":
        if not "file" in request.files:
            return "No file part in the form."
        f = request.files["file"]
        if f.filename == "":
            flash('No se selecciono un archivo')
            return redirect(url_for('arBosC'))
        if f and allowed_file(f.filename):
            filename = secure_filename(f.filename)
            if request.form.get('Encabezado') == 'on':
                Datos = pd.read_csv(f,header=None)
            else:
                Datos = pd.read_csv(f)
            NewDato=Datos.dropna(axis=1)
            NewDatos=NewDato.select_dtypes(include=['number'])
            if(len(NewDatos.columns)==0 or len(NewDatos.columns)<2):
                flash('Revisa que tu archivo tenga datos numéricos o al menos 2 caracteristicas')
                return(render_template("aybClasificacion.html"))
            try:
                Tabla=Datos.head(100).to_html(classes='table table-striped centrada')
            except:
                Tabla=Datos.to_html(classes='table table-striped centrada')
            CorrDatos = NewDatos.corr(method='pearson')
            plt.figure(figsize=(14,10))
            MatrizInf = np.triu(CorrDatos)
            sns.heatmap(CorrDatos, cmap='RdBu_r', annot=True, mask=MatrizInf)
            plt.savefig(img, format='png')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            imagen={ 'imagen': plot_url }
            Col=NewDatos.columns
            Col2=Datos.columns
            return render_template("aybClasificacion.html",Tabla=Tabla,imagen=imagen,Col=Col,Data=True,Col2=Col2)
        flash('Archivo no permitido')
        return redirect(url_for('arBosC'))
    return render_template("aybClasificacion.html")

@app.route("/arboles-bosques/clasificacion/", methods=["GET", "POST"])
def genModeloC():
    global sel,eti,depth,split,arboles,leaf,porcentaje,score,Clasificacion,reporte
    global Criterio,Importancia,Reporte,algoritm,imagen2,Tabla2,Tabla3
    if request.method == "POST":
        algoritm=int(request.form.get('algoritmo'))
        sel=request.form.getlist('sel[]')
        eti=request.form.get('etiqueta')
        depth=request.form.get('max_depth')
        split=request.form.get('min_samples_split')
        leaf=request.form.get('min_samples_leaf')
        arboles=0
        porcentaje=request.form.get('porcentaje')
        X=np.array(Datos[sel])
        Y = np.array(Datos[[eti]])
        X_train, X_validation, Y_train, Y_validation = model_selection.train_test_split(X, Y, 
                                                                    test_size = int(porcentaje)/100, 
                                                                    random_state = 0, 
                                                                    shuffle = True)
        if(algoritm==1):
            Clasificacion = DecisionTreeClassifier(max_depth=int(depth), min_samples_split=int(split), min_samples_leaf=int(leaf), random_state=0)
            Clasificacion.fit(X_train, Y_train)
            Y_Clasificacion = Clasificacion.predict(X_validation)
            Matriz_Clasificacion = pd.crosstab(Y_validation.ravel(),
                                                 Y_Clasificacion,
                                                 rownames=['Real'],
                                                 colnames=['Clasificación'])
            Tabla2=Matriz_Clasificacion.to_html(classes="table table-striped centrada")
            Criterio = Clasificacion.criterion
            Importancia = Clasificacion.feature_importances_
            score=Clasificacion.score(X_validation, Y_validation)
            reporte=classification_report(Y_validation, Y_Clasificacion)
            Importanc = pd.DataFrame({'Variable': list(Datos[sel]),
                                      'Importancia': Clasificacion.feature_importances_}).sort_values('Importancia', ascending=False)
            Tabla3=Importanc.to_html(classes="table table-striped centrada")
            Reporte = export_text(Clasificacion, feature_names = sel)
            if(len(Datos[eti].unique())>2):
                y_score = Clasificacion.predict_proba(X_validation)
                y_test_bin = label_binarize(Y_validation, classes=np.sort(Datos[eti].unique()))
                n_classes = y_test_bin.shape[1]
                fpr = dict()
                tpr = dict()
                plt.figure()
                roc_auc = dict()
                for i in range(n_classes):
                    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
                    plt.plot(fpr[i], tpr[i], color='darkorange', lw=2)
                plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('Rendimiento')
                plt.savefig(img, format='png')
                img.seek(0)
                plot_url = base64.b64encode(img.getvalue()).decode()
                imagen2={ 'imagen2': plot_url }
            else:
                RocCurveDisplay.from_estimator(Clasificacion,
                                            X_validation,
                                            Y_validation)
                plt.savefig(img, format='png')
                img.seek(0)
                plot_url = base64.b64encode(img.getvalue()).decode()
                imagen2={ 'imagen2': plot_url }
        else:
            arboles=request.form.get('arboles')
            Clasificacion = RandomForestClassifier(n_estimators=int(arboles), max_depth=int(depth), min_samples_split=int(split), min_samples_leaf=int(leaf), random_state=0)
            Clasificacion.fit(X_train, Y_train)
            Y_Clasificacion = Clasificacion.predict(X_validation)
            score=Clasificacion.score(X_validation, Y_validation)
            Matriz_Clasificacion = pd.crosstab(Y_validation.ravel(),
                                                 Y_Clasificacion,
                                                 rownames=['Real'],
                                                 colnames=['Clasificación'])
            Tabla2=Matriz_Clasificacion.to_html(classes="table table-striped centrada")
            Criterio = Clasificacion.criterion
            Importancia = Clasificacion.feature_importances_
            score=Clasificacion.score(X_validation, Y_validation)
            reporte=classification_report(Y_validation, Y_Clasificacion)
            Importanc = pd.DataFrame({'Variable': list(Datos[sel]),
                                      'Importancia': Clasificacion.feature_importances_}).sort_values('Importancia', ascending=False)
            Tabla3=Importanc.to_html(classes="table table-striped centrada")
            Estimador = Clasificacion.estimators_[10]
            Reporte = export_text(Estimador, feature_names = sel)
            if(len(Datos[eti].unique())>2):
                y_score = Clasificacion.predict_proba(X_validation)
                y_test_bin = label_binarize(Y_validation, classes=np.sort(Datos[eti].unique()))
                n_classes = y_test_bin.shape[1]
                fpr = dict()
                tpr = dict()
                plt.figure()
                roc_auc = dict()
                for i in range(n_classes):
                    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
                    plt.plot(fpr[i], tpr[i], color='darkorange', lw=2)
                plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('Rendimiento')
                plt.savefig(img, format='png')
                img.seek(0)
                plot_url = base64.b64encode(img.getvalue()).decode()
                imagen2={ 'imagen2': plot_url }
            else:
                RocCurveDisplay.from_estimator(Estimador,
                                            X_validation,
                                            Y_validation)
                plt.savefig(img, format='png')
                img.seek(0)
                plot_url = base64.b64encode(img.getvalue()).decode()
                imagen2={ 'imagen2': plot_url }
        return render_template("aybClasificacion.html",Tabla=Tabla,imagen=imagen,Col=Col,Col2=Col2,
                               Data=True,Modelo=True,sel=sel,eti=eti,porcentaje=porcentaje,
                               score=score,algoritm=algoritm,arboles=arboles,depth=depth,split=split,
                               leaf=leaf,Criterio=Criterio,Importancia=Importancia,imagen2=imagen2,
                               Tabla2=Tabla2,Reporte=Reporte,Tabla3=Tabla3,reporte=reporte)
    flash('Parámetros invalidos')
    return redirect(url_for('genModeloC'))

@app.route("/arboles-bosques/clasificacion/test", methods=["GET", "POST"])
def genClasificacion():
    if request.method == "POST":
        nuevos=[]
        q={}
        i=0
        for x in sel:
            a=str(i)
            q[x]=[float(request.form.get(a))]
            nuevos.append(float(request.form.get(a)))
            i=i+1
        test = pd.DataFrame(q)
        pr=Clasificacion.predict(test)
        return render_template("aybClasificacion.html",Tabla=Tabla,imagen=imagen,Col=Col,Col2=Col2,
                               Data=True,Modelo=True,sel=sel,eti=eti,porcentaje=porcentaje,
                               score=score,algoritm=algoritm,arboles=arboles,depth=depth,split=split,
                               leaf=leaf,Criterio=Criterio,Importancia=Importancia,imagen2=imagen2,
                               Tabla2=Tabla2,Reporte=Reporte,Tabla3=Tabla3,reporte=reporte,
                               pr=pr,nuevos=nuevos,Prueba=True)
    flash('Parámetros invalidos')
    return redirect(url_for('genClasificacion'))

if __name__ =="__main__":
    app.run(debug = True)