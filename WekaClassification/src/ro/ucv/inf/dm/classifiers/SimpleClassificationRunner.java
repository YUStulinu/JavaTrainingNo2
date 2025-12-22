package ro.ucv.inf.dm.classifiers;

import weka.classifiers.trees.J48;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

public class SimpleClassificationRunner {

    public static void main(String[] args) throws Exception {
    DataSource source = new DataSource("data/iris.training.arff");

    Instances instances = source.getDataSet();
    System.out.println("Number of instances: " + instances.size());

    instances.setClassIndex(4);
    J48 classifier = new J48();
    
    classifier.buildClassifier(instances);
//    @ATTRIBUTE sepallength  REAL
//    @ATTRIBUTE sepalwidth   REAL
//    @ATTRIBUTE petallength   REAL
//    @ATTRIBUTE petalwidth  REAL
     
    Instance instance =  new DenseInstance(5);
    instance.setDataset(instances);
    //5.1,3.5,1.4,0.2,Iris-setosa
    //5.9,3.0,5.1,1.8,Iris-virginica
    instance.setValue(0, 5.9);
    instance.setValue(1, 3.0);
    instance.setValue(2, 5.1);
    instance.setValue(3, 1.8);
    //instance.setValue(4,"Iris-virginica");
    //instance.setClassMissing();

    System.out.println(classifier);
    
    double pred = classifier.classifyInstance(instance);
    System.out.println("Instance: [" + instance + "] value: " + pred);
    System.out.println("Class : " + instance.classAttribute().value((int) pred));
  }

}
