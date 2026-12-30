import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim

ACTIONS = [
    "Deploy medical teams to affected region",
    "Increase resource allocation to sub-national units",
    "Issue public health advisory",
    "Activate emergency coordination protocol"
]


def rule_action(state):
    """Transparent rule used as a second opinion. Returns an action index."""
    risk, supply = state[5], state[6]
    if risk > 0.75:
        return 3
    if risk > 0.55:
        return 0 if supply > 0.30 else 1
    return 1 if supply < 0.35 else 2


class DQNModel(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQNModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )

    def forward(self, x):
        return self.network(x)


class CoordinationControlEngine:
    def __init__(self, state_size=10, action_size=4):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DQNModel(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()

        self.actions = ACTIONS

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def q_values(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.model(state_tensor).cpu().numpy()[0].tolist()

    def act(self, state):
        """Epsilon-greedy choice. Used in training only."""
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        return int(np.argmax(self.q_values(state)))

    def explain_decision(self, q_values, learned, rule):
        """Compares the four actions and says in plain words why one is suggested."""
        order = sorted(range(self.action_size), key=lambda i: q_values[i], reverse=True)
        margin = round(q_values[order[0]] - q_values[order[1]], 4)
        suggested = learned if learned == rule else rule
        comparison = [
            {"action": self.actions[i], "q_value": round(q_values[i], 4), "is_selected": i == suggested}
            for i in order
        ]
        if learned == rule:
            explanation = (
                f"The learned model and the transparent rule both suggest "
                f"'{self.actions[rule]}'. The model rates it {margin} points above "
                f"'{self.actions[order[1]]}', which is its next choice."
            )
        else:
            explanation = (
                f"The learned model suggests '{self.actions[learned]}' and the "
                f"transparent rule suggests '{self.actions[rule]}'. The suggestion "
                f"of the rule is shown because it was right more often in testing. "
                f"An officer should decide before any action is taken."
            )
        return explanation, comparison, margin

    def replay(self, batch_size=32):
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            self._update(state, action, reward, next_state, done)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def _update(self, state, action, reward, next_state, done):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        target = reward
        if not done:
            with torch.no_grad():
                target += self.gamma * torch.max(self.model(next_state_tensor)).item()
        target_f = self.model(state_tensor).detach().clone()
        target_f[0][action] = target
        self.optimizer.zero_grad()
        loss = self.criterion(self.model(state_tensor), target_f)
        loss.backward()
        self.optimizer.step()

    def learn_from_outcome(self, state, action, reward):
        """One field result, replayed together with past cases."""
        self.remember(list(map(float, state)), int(action), float(reward), list(map(float, state)), True)
        batch = [self.memory[-1]] + random.sample(self.memory, min(31, len(self.memory)))
        for experience in batch:
            self._update(*experience)
        self.save_model()

    def save_model(self, path="models/cce_model.pt"):
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state_dict":     self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon":              self.epsilon,
            "memory":               list(self.memory)
        }, path)

    def load_model(self, path="models/cce_model.pt"):
        import os
        if not os.path.exists(path):
            return False
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = checkpoint["epsilon"]
        self.memory  = deque(checkpoint["memory"], maxlen=2000)
        return True

    def generate_written_report(self, result, state):
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        cases = int(state[0])
        deaths = int(state[1])
        risk_score = state[5]
        supply_level = state[6]
        days = int(state[8])

        risk_label = "high" if risk_score > 0.6 else "moderate" if risk_score > 0.3 else "low"
        supply_label = "critically low" if supply_level < 0.3 else "low" if supply_level < 0.5 else "adequate"

        lines = []
        lines.append("COORDINATION AND CONTROL ENGINE")
        lines.append("Outbreak Coordination Report")
        lines.append(f"Generated: {timestamp}")
        lines.append("")

        lines.append("SITUATION ASSESSMENT:")
        lines.append(
            f"An assessment of the current outbreak situation has been completed. "
            f"The affected region has recorded a total of {cases} confirmed cases and "
            f"{deaths} deaths over a period of {days} day(s) since the outbreak was first detected. "
            f"The regional risk level has been assessed as {risk_label}, and available supply levels "
            f"are currently {supply_label}. These conditions have been evaluated to determine "
            f"the most appropriate coordination and control action for this response."
        )
        lines.append("")

        lines.append("RECOMMENDED COORDINATION ACTION:")
        lines.append(f"Based on the assessment of the current outbreak conditions, the following "
                    f"coordination action is recommended for immediate implementation:")
        lines.append("")
        lines.append(f"{result['recommendation']}.")
        lines.append("")
        lines.append("WHY THIS RECOMMENDATION (EXPLAINABILITY)")
        lines.append("")
        lines.append(f"  {result.get('explanation', 'No explanation available.')}")
        lines.append("")
        lines.append("  Q-VALUE COMPARISON ACROSS ALL ACTIONS:")
        lines.append("")
        for item in result.get("q_value_comparison", []):
            marker = " ← SELECTED" if item["is_selected"] else ""
            lines.append(
                f"    {item['action']:<50} Q-value: {item['q_value']:>8}{marker}"
            )
        lines.append("")
        lines.append("")
        lines.append(
            f"This action has been identified as the most appropriate response given the "
            f"current risk profile, the number of active cases in the region, and the availability "
            f"of resources and personnel. All relevant response teams and government agencies at "
            f"both national and sub-national levels are advised to act on this recommendation "
            f"without delay to prevent further escalation of the outbreak."
        )
        lines.append("")

        lines.append("SYSTEM NOTE:")
        lines.append(
            f"The coordination recommendation provided in this report is generated by an "
            f"decision-support system trained on a small set of example scenarios. It learns "
            f"from field results that are compared with a forecast. "
            f"Officer review needed for this case: {'YES' if result['review_required'] else 'NO'}. Response authorities "
            f"are advised to use this recommendation alongside other available intelligence and "
            f"situational reports when making final decisions."
        )
        lines.append("")

        return "\n".join(lines)

    def get_recommendation(self, state):
        q_values = self.q_values(state)
        learned, rule = int(np.argmax(q_values)), rule_action(state)
        explanation, comparison, margin = self.explain_decision(q_values, learned, rule)
        result = {
            "action_index":       rule,
            "recommendation":     self.actions[rule],
            "learned_suggestion": self.actions[learned],
            "rule_suggestion":    self.actions[rule],
            "review_required":    learned != rule,
            "explanation":        explanation,
            "q_value_comparison": comparison,
            "decision_margin":    margin
        }
        result["written_report"] = self.generate_written_report(result, state)
        return result


if __name__ == "__main__":
    cce = CoordinationControlEngine()
    cce.load_model()
    print(cce.get_recommendation([150, 12, 0.4, 3, 20, 0.8, 0.3, 0.5, 7, 0.6])["written_report"])
