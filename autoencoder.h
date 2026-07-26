//
// Created by cartercpp on 7/26/26.
//

#ifndef AUTOENCODER_AUTOENCODER_H
#define AUTOENCODER_AUTOENCODER_H

#include <vector>
#include <algorithm>
#include <ranges>
#include <cstddef>
#include "neural_network.h"

class autoencoder
{
public:

    // CONSTRUCTORS

    explicit autoencoder(const std::vector<int>& activationsPerLayer, double learningRate = 0.01)
        : m_encoder{activationsPerLayer, learningRate}, m_decoder{Reverse(activationsPerLayer), learningRate}
    {}

    // METHODS

    std::vector<double> encode(const std::vector<double>& input) const
    {
        return m_encoder.forward(input).back();
    }

    std::vector<double> decode(const std::vector<double>& input) const
    {
        return m_decoder.forward(input).back();
    }

    void train(const std::vector<std::vector<double>>& data, std::size_t epochs)
    {
        for (std::size_t epoch = 0; epoch < epochs; ++epoch)
            for (const std::vector<double>& batch : data)
            {
                const std::vector<std::vector<double>>
                    encodingActivations{m_encoder.forward(batch)},
                    decodingActivations{m_decoder.forward(encodingActivations.back())};

                std::vector<double> lossGradients(batch.size(), 0);
                for (std::size_t i = 0; i < batch.size(); ++i)
                    lossGradients[i] = decodingActivations.back()[i] - batch[i];

                const std::vector<double> decoderGradients{m_decoder.backward(decodingActivations, lossGradients)};
                m_encoder.backward(encodingActivations, decoderGradients);
            }
    }

private:

    template <typename T>
    static std::vector<T> Reverse(std::vector<T> vec)
    {
        std::ranges::reverse(vec);
        return vec;
    }

    neural_network m_encoder,
                   m_decoder;
};

#endif //AUTOENCODER_AUTOENCODER_H