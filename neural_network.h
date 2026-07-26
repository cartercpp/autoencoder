//
// Created by cartercpp on 7/26/26.
//

#ifndef AUTOENCODER_NEURAL_NETWORK_H
#define AUTOENCODER_NEURAL_NETWORK_H

#include <stdexcept>
#include <initializer_list>
#include <vector>
#include <utility>
#include <random>

class neural_network
{
private:

    using WeightMatrix = std::vector<std::vector<double>>;
    using BiasVector = std::vector<double>;

public:

    // CONSTRUCTORS

    explicit neural_network(const std::vector<int>& activationsPerLayer, double learningRate = 0.01)
        : m_activationsPerLayer{activationsPerLayer}, m_learningRate{learningRate}
    {
        for (const int layerSize : activationsPerLayer)
            if (layerSize <= 0)
                throw std::invalid_argument{"Each layer must have at least one activation"};

        const int layers = static_cast<int>(activationsPerLayer.size());
        if (layers < 3)
            throw std::invalid_argument{"Neural networks must have at least 3 layers"};

        m_weightMatrices.reserve(layers);
        m_biasVectors.reserve(layers);

        std::random_device rd;
        std::uniform_real_distribution<double> dist(-1, 1);

        for (int layer = 1; layer < layers; ++layer)
        {
            const int prevLayerSize = activationsPerLayer[layer - 1],
                      layerSize = activationsPerLayer[layer];

            WeightMatrix weights(layerSize, std::vector<double>(prevLayerSize, 0));
            for (int i = 0; i < layerSize; ++i)
                for (int i2 = 0; i2 < prevLayerSize; ++i2)
                    weights[i][i2] = dist(rd);

            BiasVector biases(layerSize, 0);

            m_weightMatrices.emplace_back(std::move(weights));
            m_biasVectors.emplace_back(std::move(biases));
        }
    }

    // METHODS

    std::vector<std::vector<double>> forward(const std::vector<double>& input) const
    {
        if (input.size() != m_activationsPerLayer[0])
            throw std::invalid_argument{"Incorrect # of inputs given"};

        const int layers = static_cast<int>(m_activationsPerLayer.size());

        std::vector<std::vector<double>> activations;
        activations.reserve(layers);
        activations.push_back(input);

        for (int layer = 0; layer + 1 < layers; ++layer)
        {
            const std::vector<double>& sourceActivations{activations[layer]};
            const WeightMatrix& sourceWeights{m_weightMatrices[layer]};
            const BiasVector& sourceBiases{m_biasVectors[layer]};
            const int sourceSize = m_activationsPerLayer[layer],
                      destSize = m_activationsPerLayer[layer + 1];

            std::vector<double> destActivations(destSize, 0);
            for (int destNeuron = 0; destNeuron < destSize; ++destNeuron)
            {
                double weightedSum = sourceBiases[destNeuron];

                for (int sourceNeuron = 0; sourceNeuron < sourceSize; ++sourceNeuron)
                    weightedSum += sourceActivations[sourceNeuron] * sourceWeights[destNeuron][sourceNeuron];

                destActivations[destNeuron] = Relu(weightedSum);
            }

            activations.emplace_back(std::move(destActivations));
        }

        return activations;
    }

    std::vector<double>
        backward(const std::vector<std::vector<double>>& activations, const std::vector<double>& outputGradients)
    {
        const int outputs = m_activationsPerLayer.back();
        if (outputGradients.size() != outputs)
            throw std::invalid_argument{"Incorrect # of output gradients given"};

        const int layers = static_cast<int>(m_activationsPerLayer.size());

        std::vector<double> delta{outputGradients};
        for (int i = 0; i < outputs; ++i)
            delta[i] *= ReluDerivative(activations.back()[i]);

        for (int layer = layers - 2; layer >= 0; --layer)
        {
            const std::vector<double>& sourceActivations{activations[layer]};
            WeightMatrix& sourceWeightsRef{m_weightMatrices[layer]};
            BiasVector& sourceBiasesRef{m_biasVectors[layer]};
            const int sourceSize = m_activationsPerLayer[layer],
                      destSize = m_activationsPerLayer[layer + 1];

            std::vector<double> newDelta(sourceSize, 0);
            for (int sourceNeuron = 0; sourceNeuron < sourceSize; ++sourceNeuron)
            {
                double cost = 0;

                for (int destNeuron = 0; destNeuron < destSize; ++destNeuron)
                    cost += delta[destNeuron] * sourceWeightsRef[destNeuron][sourceNeuron];

                if (layer > 0)
                    cost *= ReluDerivative(sourceActivations[sourceNeuron]);

                newDelta[sourceNeuron] = cost;
            }

            for (int destNeuron = 0; destNeuron < destSize; ++destNeuron)
            {
                for (int sourceNeuron = 0; sourceNeuron < sourceSize; ++sourceNeuron)
                    sourceWeightsRef[destNeuron][sourceNeuron]
                        -= m_learningRate * delta[destNeuron] * sourceActivations[sourceNeuron];

                sourceBiasesRef[destNeuron] -= m_learningRate * delta[destNeuron];
            }

            std::swap(delta, newDelta);
        }

        return delta;
    }

private:

    static constexpr double Relu(double x)
    {
        return (x > 0) ? x : 0;
    }

    static constexpr double ReluDerivative(double x)
    {
        return x > 0;
    }

    std::vector<WeightMatrix> m_weightMatrices;
    std::vector<BiasVector> m_biasVectors;
    std::vector<int> m_activationsPerLayer;
    double m_learningRate;
};

#endif //AUTOENCODER_NEURAL_NETWORK_H