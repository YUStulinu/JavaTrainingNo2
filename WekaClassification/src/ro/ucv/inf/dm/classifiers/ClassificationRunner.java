package ro.ucv.inf.dm.classifiers;

import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.trees.J48;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;

public class ClassificationRunner {

  /**
   * Creaza un clasificator prin antrenarea utilizand datasetul
   * transmis ca parametru.
   * 
   * @param trainingDataSetPath Calea catre dataset-ul de antrenament (ARFF sau CSV).
   * @param trainingOptions Parametri pentru algoritmul de antrenare.
   * 
   * @return Modelul de clasificator obtinut in urma antrenarii.
   * @throws Exception 
   */
  public static Classifier createClasifier(String trainingDataSetPath, String trainingOptions)
      throws Exception {
    //Se incarca dataset-ul.
    DataSource source = new DataSource(trainingDataSetPath);

    Instances instances = source.getDataSet();
    System.out.println("Numarul de instante din multimea de antrenament: " + instances.size());

    int classIndex = instances.numAttributes() - 1;
    // Setam ultimul atribut ca fiind clasa
    instances.setClassIndex(classIndex);
    J48 classifier = new J48();

    if (trainingOptions != null) {
      String options[] = weka.core.Utils.splitOptions(trainingOptions);
      classifier.setOptions(options);
    }

    classifier.buildClassifier(instances);

    return classifier;
  }
  
  /**
   * Clasifica o multime de inregistrari noi.
   * 
   * @param classifier Modelul de clasificator obtinut in urma antrenarii.
   * @param unseenDataSetPath Calea catre dataset-ul cu inregistrari noi (ARFF sau CSV).
   * 
   * @throws Exception
   */
  public static void classifyInstances(Classifier classifier, String unseenDataSetPath)
      throws Exception {
    DataSource source = new DataSource(unseenDataSetPath);

    Instances instances = source.getDataSet();
    System.out.println("Numarul de instante: " + instances.size());
    int classIndex = instances.numAttributes() - 1;
    // Setam ultimul atribut ca fiind clasa
    instances.setClassIndex(classIndex);
    for (Instance instance : instances) {
      String realClass = instance.stringValue(classIndex);
      //Stergem valoarea atributului clasa. 
      instance.setClassMissing();
      double pred = classifier.classifyInstance(instance);
      String predictedClass = instance.classAttribute().value((int) pred);

      System.out.println("Clasific Instanta: [" + instance + "] \t in clasa : " + predictedClass
          + "\t clasa reala: " + realClass);
    }
  }

  /**
   * Salveaza intr-un fisier un clasificator obtinut in urma antrenarii.
   * 
   * @param classifier Modelul de clasificator ce se va salva.
   * @param modelPath Calea fisierului in care se salveaza modelul.
   * 
   * @throws Exception
   */
  public static void saveModel(Classifier classifier, String modelPath) throws Exception {
    SerializationHelper.write(modelPath, classifier);
  }

  /**
   * Incarca un clasificator dintr-un fisier.
   * 
   * @param modelPath Calea fisierului din care se incarca modelul.
   * 
   * @return Modelul de clasificator antrenat.
   * 
   * @throws Exception
   */
  public static Classifier loadModel(String modelPath) throws Exception {
    Classifier classifier = (Classifier) SerializationHelper.read(modelPath);
    return classifier;
  }

  /**
   * Evalueaza un clasificator.
   * 
   * @param classifier Modelul de clasificator.
   * 
   * @param trainingDataSetPath Fisierul cu datele utilizate la antrenare.
   * @param testDataSetPath Fisierul cu datele de test.
   * 
   * @throws Exception
   */
  public static void evaluateClassifer(Classifier classifier, String trainingDataSetPath,
      String testDataSetPath) throws Exception {
    DataSource trainingSource = new DataSource(trainingDataSetPath);

    Instances trainingInstances = trainingSource.getDataSet();
    trainingInstances.setClassIndex(trainingInstances.numAttributes() - 1);

    DataSource testSource = new DataSource(testDataSetPath);

    Instances testInstances = testSource.getDataSet();
    testInstances.setClassIndex(testInstances.numAttributes() - 1);

    Evaluation evaluation = new weka.classifiers.Evaluation(trainingInstances);
    evaluation.evaluateModel(classifier, testInstances);
    System.out.println(evaluation.toSummaryString("\nResults\n======\n", false));

  }

  public static void main(String[] args) throws Exception {
    String modelPath = "data/iris.j48.model";
    String trainingDataSetPath = "data/iris.training.arff";
    String unseenDataSetPath = "data/iris.unseen.arff";

    String trainingOptions = "-C 0.25 -M 2";
    Classifier classifier = createClasifier(trainingDataSetPath, trainingOptions);

    evaluateClassifer(classifier, trainingDataSetPath, unseenDataSetPath);
    //Salvam modelul obtinut in urma antrenarii
    saveModel(classifier, modelPath);
    
    //Incarcam modelul obtinut in urma antrenarii
    Classifier loadedClassifier = loadModel(modelPath);
    //Clasificam inregistrari noi, nevazute anterior  
    classifyInstances(loadedClassifier, unseenDataSetPath);
  }
}
