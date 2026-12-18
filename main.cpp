#include "actor_critic.h"
#include "dpg.h"
#include "reinforce.h"
#include <chrono>
class MyPolicy : public stochastic {
public:
    torch::nn::Linear fc1, out, out_logsigma;

    MyPolicy() : fc1(register_module("fc1", torch::nn::Linear(3, 64))),
                 out(register_module("out", torch::nn::Linear(64, 1))),
                 out_logsigma(register_module("out_sigma", torch::nn::Linear(64, 1))) {}

    std::tuple<torch::Tensor, torch::Tensor> forward(torch::Tensor x)
    {
        x = torch::relu(fc1(x));
        // FIX: same limit as MyPolicy2: the average action stays inside -2.5..2.5 N m.
        torch::Tensor mu = 2.5 * torch::tanh(out(x));
        // FIX: limit the spread too: sigma = e^logsigma between e^-5 = 0.007 and e^0 = 1 N m.
        // The motor cuts every torque to 2.5, so a huge sigma looked no worse to the learning
        // and it drifted up (to 585 in a test): every action became a random full push.
        torch::Tensor logsigma = torch::clamp(out_logsigma(x), -5.0, 0.0);

        return {mu, logsigma};
    }
};

class MyPolicy2 : public deterministic {
public:
    torch::nn::Linear fc1, out, out_logsigma;

    MyPolicy2() : fc1(register_module("fc1", torch::nn::Linear(3, 64))),
                  out(register_module("out", torch::nn::Linear(64, 1))),
                  out_logsigma(register_module("out_sigma", torch::nn::Linear(64, 1))) {}

    std::tuple<torch::Tensor, torch::Tensor> forward(torch::Tensor x)
    {
        x = torch::relu(fc1(x));
        // FIX: keep the action inside the motor limit, -2.5..2.5 N m (tanh is between -1 and 1).
        // Without a limit the actor pushed past 2.5, where the motor gives 2.5 anyway, so the critic
        // could not tell those actions apart; the actor kept going and got stuck at full torque.
        torch::Tensor mu = 2.5 * torch::tanh(out(x));
        torch::Tensor logsigma = out_logsigma(x);

        return {mu, logsigma};
    }
};

class MyCritic : public criticgeneral {
public:
    torch::nn::Linear fc1, out;

    MyCritic() : fc1(register_module("fc1", torch::nn::Linear(4, 64))),
                 out(register_module("out", torch::nn::Linear(64, 1))) {}

    torch::Tensor forward(torch::Tensor states, torch::Tensor action)
    {
        torch::Tensor x = torch::cat({states, action.unsqueeze(1)}, 1); // check for errors
        x = torch::relu(fc1(x));
        x = out(x);

        return {x};
    }
};

int main()
{

    // example

    std::shared_ptr<policygeneral> pol = std::make_shared<MyPolicy>();
    std::shared_ptr<criticgeneral> cr = std::make_shared<MyCritic>();
    std::shared_ptr<environment> env = std::make_shared<pendulum>();

    std::shared_ptr<policygeneral> pol2 = std::make_shared<MyPolicy2>();
    // FIX (dpg): slow copies of the DPG policy and critic (same networks, separate weights)
    std::shared_ptr<policygeneral> pol2_target = std::make_shared<MyPolicy2>();
    std::shared_ptr<criticgeneral> cr_target = std::make_shared<MyCritic>();

    // std::shared_ptr<pendulum>env;
    pol->to(torch::kDouble);
    cr->to(torch::kDouble);
    pol2->to(torch::kDouble);
    pol2_target->to(torch::kDouble);
    cr_target->to(torch::kDouble);

    //---UNCOMENT THE ALGORITHM YOU WANT TO RUN---//
    //algorithm* algo = new ac(pol, cr, env, 0.0005, 0.001);
    //algorithm* algo = new dpg(pol2, cr, env, 0.0005, 0.001, pol2_target, cr_target);
     algorithm* algo = new reinforce(pol, cr, env, 0.0005, 1e-3);

     // FIX: start with no slots. empty({1}) made one slot that was never set: it held leftover memory (garbage).
     torch::Tensor R = torch::empty({0});
     //std::cout<<R;
    auto start = std::chrono::steady_clock::now();

    for (int episode = 0; episode < 10000; episode++) {
        if (episode%10==0) {
            //std::cout << "episode: " << episode << std::endl;
        }
        algo->run_episode();
        algo->preprocess_states(algo->states);
        algo->step();
        //std::cout<<torch::tensor({algo->sum_of_rewards});

        //std::cout << "NORM: " << torch::nn::utils::parameters_to_vector(pol->parameters()).norm().item<double>() << std::endl;
        R=torch::cat({R, torch::tensor({algo->sum_of_rewards})}, 0);
        if (episode%50==0) {
            //std::cout << "Avg. returns: " << (torch::mean(R)).item() << std::endl;
            // FIX: average of the last 50 episodes only, so the number shows how the policy does now.
            torch::Tensor last = R.slice(0, std::max<int64_t>(0, R.size(0) - 50));
            std::cout << episode<<", " << (torch::mean(last)).item()<<", "  << algo->policy_loss.item()<< std::endl;

        }
    }
    auto end = std::chrono::steady_clock::now();
    auto diff = end - start;
    auto diff_sec = std::chrono::duration_cast<std::chrono::seconds>(diff);
    std::cout << "seconds"<<diff_sec.count() << std::endl;
    return 0;
}
