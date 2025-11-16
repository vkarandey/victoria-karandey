import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
import warnings
import os
warnings.filterwarnings('ignore')

# Создаем папки если они не существуют
os.makedirs('data', exist_ok=True)
os.makedirs('results', exist_ok=True)

class FeatureEngineeredRL:
    def __init__(self, state_dim, action_dim=3, learning_rate=0.001):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(), 
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
        
        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=learning_rate, weight_decay=1e-4)
        self.label_encoders = {}
        
    def _engineer_features(self, df): # тут генерю фичи
        features = ['recency', 'history', 'mens', 'womens', 'newbie']
        X = df[features].copy()

        for feature in ['zip_code', 'channel']:
            if feature in df.columns:
                if feature not in self.label_encoders:
                    self.label_encoders[feature] = LabelEncoder()
                    self.label_encoders[feature].fit(df[feature].fillna('Unknown'))
                X[feature] = self.label_encoders[feature].transform(df[feature].fillna('Unknown'))
        
        X['recency_history'] = X['recency'] * X['history']
        X['recency_mens'] = X['recency'] * X['mens']
        X['recency_womens'] = X['recency'] * X['womens'] 
        X['history_mens'] = X['history'] * X['mens']
        X['history_womens'] = X['history'] * X['womens']
        X['mens_womens'] = X['mens'] * X['womens']
        X['recency_newbie'] = X['recency'] * X['newbie']
        X['history_newbie'] = X['history'] * X['newbie']
        
        X['recency_sq'] = X['recency'] ** 2
        X['history_sq'] = X['history'] ** 2
        X['recency_cubed'] = X['recency'] ** 3
        X['history_cubed'] = X['history'] ** 3
        X['recency_log'] = np.log1p(np.abs(X['recency']) + 1)
        X['history_log'] = np.log1p(X['history'] + 1)

        X['total_interest'] = X['mens'] + X['womens']
        X['interest_ratio'] = (X['mens'] + 0.1) / (X['womens'] + 0.1)
        X['interaction_power'] = X['recency'] * X['history'] * X['total_interest']
        X['value_score'] = X['history'] * X['total_interest']
        X['engagement_score'] = X['recency'] * X['total_interest']
        
        X['mens_heavy'] = ((X['mens'] == 1) & (X['womens'] == 0)).astype(int)
        X['womens_heavy'] = ((X['womens'] == 1) & (X['mens'] == 0)).astype(int)
        X['both_interests'] = ((X['mens'] == 1) & (X['womens'] == 1)).astype(int)
        X['no_interest'] = ((X['mens'] == 0) & (X['womens'] == 0)).astype(int)
        
        X['high_value'] = (X['history'] > X['history'].median()).astype(int)
        X['recent'] = (X['recency'] < X['recency'].median()).astype(int)
        X['new_customer'] = (X['newbie'] == 1).astype(int)
        
        X['cluster_1'] = (X['recency'] * 0.3 + X['history'] * 0.7).round(2)
        X['cluster_2'] = (X['mens'] * 0.6 + X['womens'] * 0.4).round(2)
        
        X['recency_history_mens'] = X['recency'] * X['history'] * X['mens']
        X['recency_history_womens'] = X['recency'] * X['history'] * X['womens']
        return X.values
    
    def _action_to_idx(self, action):
        action_map = {'Mens E-Mail': 0, 'Womens E-Mail': 1, 'No E-Mail': 2}
        return action_map.get(action, 0)
    
    def _compute_snips(self, probs, actions, rewards):
        target_probs = probs[np.arange(len(actions)), actions]
        behavior_probs = np.full(len(actions), 1/3.0)
        weights = target_probs / behavior_probs
        return np.sum((weights / np.sum(weights)) * rewards)
    
    def _compute_best_static(self, train_df):
        """Вычисление best_static через IPS"""
        actions = train_df['segment'].apply(self._action_to_idx).values
        rewards = train_df['visit'].values
        behavior_probs = np.full(len(train_df), 1/3.0)
        
        static_scores = {}
        for action_idx, action_name in enumerate(['Mens E-Mail', 'Womens E-Mail', 'No E-Mail']):
            mask = (actions == action_idx)
            if mask.sum() > 0:
                weights = 1.0 / behavior_probs[mask]
                normalized_weights = weights / np.sum(weights)
                static_score = np.sum(normalized_weights * rewards[mask])
                static_scores[action_name] = static_score
        
        best_static = max(static_scores.values())
        print(f"Best static target: {best_static:.6f}")
        return best_static
    
    def predict_proba(self, test_df, temperature=0.02):
        states = self._engineer_features(test_df)
        with torch.no_grad():
            states_tensor = torch.FloatTensor(states)
            logits = self.policy_net(states_tensor)
            probabilities = torch.softmax(logits / temperature, dim=1).numpy()
        
        probabilities = probabilities / np.sum(probabilities, axis=1, keepdims=True)
        return probabilities
    
class Reinforce(FeatureEngineeredRL):
    def fit(self, train_df, epochs=600):
        
        states = self._engineer_features(train_df)
        actions = train_df['segment'].apply(self._action_to_idx).values
        rewards = train_df['visit'].values.astype(np.float32)
        
        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.LongTensor(actions)
        rewards_tensor = torch.FloatTensor(rewards)
        
        baseline = torch.mean(rewards_tensor)
        best_score = -float('inf')
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            
            logits = self.policy_net(states_tensor)
            probs = torch.softmax(logits, dim=1)
            log_probs = torch.log(probs[torch.arange(len(actions)), actions_tensor] + 1e-8)
            
            advantages = rewards_tensor - baseline
            policy_loss = -torch.mean(advantages * log_probs)
            
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1).mean()
            loss = policy_loss - 0.02 * entropy
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            if epoch % 50 == 0:
                with torch.no_grad():
                    current_probs = torch.softmax(self.policy_net(states_tensor), dim=1).numpy()
                    snips = self._compute_snips(current_probs, actions, rewards)
                    best_static = self._compute_best_static(train_df)
                    score = snips - best_static
                    
                    if score > best_score:
                        best_score = score
                        print(f'Epoch {epoch}: NEW BEST! SNIPS: {snips:.6f}, Score: {score:.6f}')
                    else:
                        print(f'Epoch {epoch}: SNIPS: {snips:.6f}, Score: {score:.6f}')
        
        return best_score

# Чтение данных из папки data
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

sample_engineer = FeatureEngineeredRL(1, 1)
sample_features = sample_engineer._engineer_features(train_df.iloc[:1])
state_dim = sample_features.shape[1]

reinforce_model = Reinforce(state_dim, learning_rate=0.0008)

score = reinforce_model.fit(train_df, epochs=600)
predictions = reinforce_model.predict_proba(test_df, temperature=0.015)


def create_submission(predictions):
    """
    Пропишите здесь создание файла submission.csv в папку results
    !!! ВНИМАНИЕ !!! ФАЙЛ должен иметь именно такого названия
    """

    # Создать пандас таблицу submission
    submission = pd.DataFrame({
        'id': test_df['id'],
        'p_mens_email': predictions[:, 0],
        'p_womens_email': predictions[:, 1],
        'p_no_email': predictions[:, 2]
    })
    
    os.makedirs('results', exist_ok=True)
    submission_path = 'results/submission.csv'
    submission.to_csv(submission_path, index=False)
    
    print(f"Submission файл сохранен: {submission_path}")
    
    return submission_path


def main():
    """
    Главная функция программы
    
    Вы можете изменять эту функцию под свои нужды,
    но обязательно вызовите create_submission() в конце!
    """
    print("=" * 50)
    print("Запуск решения соревнования")
    print("=" * 50)
    
    # Создание submission файла (ОБЯЗАТЕЛЬНО!)
    create_submission(predictions)
    
    print("=" * 50)
    print("Выполнение завершено успешно!")
    print("=" * 50)


if __name__ == "__main__":
    main()
