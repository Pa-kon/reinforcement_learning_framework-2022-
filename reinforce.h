#ifndef FRAMEWORK_REINFORCE_H
#define FRAMEWORK_REINFORCE_H
#include "algorithm.h"

class reinforce : public algorithm {

private:

public:
    reinforce(std::shared_ptr<policygeneral> pol, std::shared_ptr<criticgeneral> cr, std::shared_ptr<environment> envi, double policy_learning_rate, double critic_learning_rate) : algorithm(pol, cr, envi, policy_learning_rate, critic_learning_rate)
    {
    }

    void preprocess_states(torch::Tensor states)
    {
    }

    void step()
    {
        torch::Tensor sigma2;
        torch::Tensor mu2;
        torch::Tensor logsigma2;
        states = states.index({torch::indexing::Slice(0, states.size(0) - 1, 1)}).detach();
        //std::cout<<states;
        std::tie(mu2, logsigma2) = policy->forward(states);
        sigma2 = torch::exp(logsigma2);
        torch::Tensor sampler2;
        {
            torch::NoGradGuard no_grad;
            sampler2 = torch::randn({states.size(0), 1}) * sigma2 + mu2;
        }
        auto pdf2 = (1.0 / (sigma2 * std::sqrt(2.0 * M_PI))) * torch::exp(-0.5 * torch::pow((sampler2 - mu2) / sigma2, 2));
        auto log_prob2 = torch::log(pdf2);
        //std::cout<<returns<<std::endl;

        policy_loss = torch::sum(log_prob2.squeeze(1)*returns);

        optimizer_policy->zero_grad();
        policy_loss.backward();
        optimizer_policy->step();
    }
};
#endif // FRAMEWORK_REINFORCE_H
