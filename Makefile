.PHONY: install test lint format clean demo benchmark

install:
	pip install -r requirements.txt
	pip install ruff mypy pytest-cov

test:
	cd src && pytest ../tests/unit/ -v --cov=. --cov-report=term-missing

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache coverage.xml

demo:
	cd src && python -c "\
import math; \
from optimizer.bayesian import HyperparameterSpace; \
from optimizer.study import Study, StudyConfig; \
space = HyperparameterSpace(); \
space.add_float('x1',-5,10); \
space.add_float('x2',0,15); \
def branin(p,r): \
    x1,x2=p['x1'],p['x2']; \
    return (x2-5.1/(4*math.pi**2)*x1**2+5/math.pi*x1-6)**2+10*(1-1/(8*math.pi))*math.cos(x1)+10; \
study=Study(space,branin,StudyConfig(n_trials=25,max_resource=1,min_resource=1)); \
r=study.run(); \
print(r.summary())"

benchmark:
	cd src && python -c "\
import math; \
from optimizer.bayesian import HyperparameterSpace; \
from optimizer.study import compare_to_random_search; \
space = HyperparameterSpace(); \
space.add_float('x1',-5,10); \
space.add_float('x2',0,15); \
def branin(p,r): \
    x1,x2=p['x1'],p['x2']; \
    return (x2-5.1/(4*math.pi**2)*x1**2+5/math.pi*x1-6)**2+10*(1-1/(8*math.pi))*math.cos(x1)+10; \
c=compare_to_random_search(space,branin,n_trials=25,max_resource=1); \
print(f'BO: {c[\"bo_best\"]:.4f} | Random: {c[\"random_best\"]:.4f}')"
