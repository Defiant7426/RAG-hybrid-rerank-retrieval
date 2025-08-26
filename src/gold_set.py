import json

# Definimos los golden set
gold_set = {
    "query_1": {
        "question": "Which methods are compared for forecasting water demand time series?",
        "expected_ids": ["0705.0969"]
    },
    "query_2": {
        "question": "How can neural networks handle inputs with missing values in online processing?",
        "expected_ids": ["0705.1031"]
    },
    "query_3": {
        "question": "What is a balanced interval pattern in data mining?",
        "expected_ids": ["0705.1110"]
    },
    "query_4": {
        "question": "How can artificial intelligence help in predicting or managing interstate conflicts?",
        "expected_ids": ["0705.1209"]
    },
    "query_5": {
        "question": "What are symbolic controllers in evolutionary robotics?",
        "expected_ids": ["0705.1244"]
    },
    "query_6": {
        "question": "What approach is used for multi-cellular developmental design and how does it ensure robustness?",
        "expected_ids": ["0705.1309"]
    },
    "query_7": {
        "question": "Is consciousness computable according to artificial intelligence or quantum computing research?",
        "expected_ids": ["0705.1617"]
    },
    "query_8": {
        "question": "How is artificial intelligence applied for data reduction in mechanical engineering, specifically vibration signals?",
        "expected_ids": ["0705.1673"]
    },
    "query_9": {
        "question": "What logic framework can represent temporal aspects of actions like duration, preconditions, and results?",
        "expected_ids": ["0705.1999"]
    },
    "query_10": {
        "question": "What are multi-dimensional recurrent neural networks and what tasks can they be applied to?",
        "expected_ids": ["0705.2011"]
    },
    "query_11": {
        "question": "How are artificial neural networks used to predict the response of structures under earthquake motion?",
        "expected_ids": ["0705.2235"]
    },
    "query_12": {
        "question": "What are the applications of artificial neural networks and support vector machines in engineering?",
        "expected_ids": ["0705.0969", "0705.1209", "0705.1673", "0705.2235"]
    },
    "query_13": {
        "question": "How was Aleph modified to support parallel evaluation of clauses using MPI?",
        "expected_ids": ["0708.1527"]
    },
    "query_14": {
        "question": "What computational device based on light was proposed to solve the subset-sum problem?",
        "expected_ids": ["0708.1964"]
    },
    "query_15": {
        "question": "What is compositional semantics grounded in commonsense metaphysics?",
        "expected_ids": ["0708.2303"]
    },
    "query_16": {
        "question": "What inequality defines the limits of the structure from motion problem with multiple cameras and points?",
        "expected_ids": ["0708.2432"]
    },
    "query_17": {
        "question": "How is Ullman’s theorem applied to reconstruct 3D points from orthographic cameras?",
        "expected_ids": ["0708.2438"]
    },
    "query_18": {
        "question": "What methods exist for space and camera path reconstruction using omni-directional vision?",
        "expected_ids": ["0708.2442"]
    },
    "query_19": {
        "question": "What is the technique of raising a hardness result in computational complexity?",
        "expected_ids": ["0708.4170"]
    },
    "query_20": {
        "question": "What are the key historical milestones of Artificial Intelligence and its outlook for the next 25 years?",
        "expected_ids": ["0708.4311"]
    },
    "query_21": {
        "question": "How can ultrametric algorithmic information be used to quantify complex objects?",
        "expected_ids": ["0709.0116"]
    },
    "query_22": {
        "question": "What algorithm generates binary sequences that appear subjectively random to humans?",
        "expected_ids": ["0709.0178"]
    },
    "query_23": {
        "question": "What are Qualitative Belief Conditioning Rules (QBCR) and how are they applied in belief revision?",
        "expected_ids": ["0709.0522"]
    },
    "query_24": {
        "question": "Which papers deal with structure from motion and 3D reconstruction problems?",
        "expected_ids": ["0708.2432", "0708.2438", "0708.2442"]
    },
    "query_25": {
        "question": "Which works address the theoretical foundations or history of artificial intelligence?",
        "expected_ids": ["0708.4311", "0709.0116", "0709.0522"]
    }
}

# lo guardamos en un archivo JSON para utilizarlo mas adelante
with open("../data/gold_set.json", "w") as f:
    json.dump(gold_set, f, indent = 4)

print("Gold Set Creado y guardado en 'data/gold_set.json'")