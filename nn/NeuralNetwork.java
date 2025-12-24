package nn;

public class NeuralNetwork {

    Layer[] layers;

    public NeuralNetwork(int[] layerSizes) {
        layers = new Layer[layerSizes.length - 1];

        for (int i = 0; i < layers.length; i++) {
            layers[i] = new Layer(layerSizes[i], layerSizes[i + 1]);
        }
    }

    //fill all of the neutrons
    public double[] clacFinalOutput(double[] inputs) {
        double[] ans = inputs;
        for (Layer ele : layers) {
            ans = ele.calcOutput(ans);
        }
        return ans;
    }

    //gives the index of the final output
    public double findMaxVal(double[] inputs) {
        double[] ans = clacFinalOutput(inputs);
        double max = ans[0];
        for (double ele : ans) {
            max = Math.max(max, ele);
        }
        int count = 0;
        for (double ele : ans) {
            if (ele == max) {
                return count;
            }
            count++;
        }
        return 0;
    }

    public record DataPoint(double[] inputs, double[] expectedOutputs) {

    }

    public double Cost(DataPoint datapoint) {
        double[] output = clacFinalOutput(datapoint.inputs());
        double errorCost = 0;

        Layer outputLayer = layers[layers.length - 1];
        for (int i = 0; i < outputLayer.outputs.length; i++) {
            errorCost += outputLayer.errorCost(output[i], datapoint.expectedOutputs()[i]);
        }
        return errorCost;
    }

    //finds average cost
    public double avgCost(DataPoint[] datapoints) {
        double cost = 0;
        for (DataPoint ele : datapoints) {
            cost += Cost(ele);
        }
        return cost / datapoints.length;
    }

    //backpropagation
    public void updateAllGradient(DataPoint datapoints) {
        clacFinalOutput(datapoints.inputs());
        // [layers.length-1] would be the output layer
        Layer outputLayer = layers[layers.length - 1];
        double[] nodeValues = outputLayer.calcOutputNodeValues(datapoints.expectedOutputs());
        outputLayer.updateGradient(nodeValues);

        //looping through all the hidden layers
        for (int i = layers.length - 2; i >= 0; i--) {
            Layer hiddenLayer = layers[i];
            nodeValues = hiddenLayer.calcHiddenLayerNodeValues(layers[i + 1], nodeValues);
            hiddenLayer.updateGradient(nodeValues);
        }
    }

    public void applyAllGradients(double learnRate) {
        for (Layer layer : layers) {
            layer.applyGradients(learnRate);
        }
    }

    public void clearAllGradients() {
        for (Layer layer : layers) {
            layer.clearGradient();
        }
    }

    public void learn(DataPoint[] traingingBatch, double learningRate) {
        for (DataPoint ele : traingingBatch) {
            updateAllGradient(ele);
        }

        applyAllGradients(learningRate/ traingingBatch.length);

        clearAllGradients();
    }

}
