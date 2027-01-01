#!/bin/bash
set -e

trap 'catch $? $LINENO' EXIT
catch() {
    if [ $1 -ne 0 ]; then
        echo "======================================================"
        echo "脚本失败于第 $2 行，退出码: $1"
        echo "失败阶段: $FAILED_STEP"
        exit 1
    fi
}

FAILED_STEP="安装依赖"
python -m pip install -r ../requirements.txt

FAILED_STEP="编译 teco kernel"
echo "======================================================"
echo "compile teco kernel"
pushd ..
    source /opt/tecoai/setvars.sh && bash ./build.sh --build teco
popd

FAILED_STEP="编译测试"
echo "======================================================"
echo "compile test"
pushd ../test
    source ./env.sh
    bash ./build.sh --arch teco
popd

ops=$(python ./get_op.py)

FAILED_STEP="运行 teco kernel 测试"
echo "======================================================"
echo "run teco kernel"
mkdir -pv ../test/tools/result_teco
pushd ../test/tools/result_teco
    set -x
    python ../unit_test_v2.py --gid=0 --cases_dir ../../zoo/ --perf_repeat 50 --warm_repeat 3 --test_name "$ops"
    mv *xlsx result_teco.xlsx 2>/dev/null || true
    mv ./log/*/*log ./result_teco.log 2>/dev/null || true
popd

FAILED_STEP="构建和安装 python api"
echo "======================================================"
echo "build and install python api"
pushd ..
    python -m pip uninstall -y tecoops 2>/dev/null || true
    python setup.py bdist_wheel
    python -m pip install --force-reinstall ./dist/tecoops-*.whl
popd

# The rejection contract uses mocks, so it can also run on source archives
# where get_op.py cannot infer the affected operators from git.
if [[ -z "$ops" || ";$ops;" == *";flash_attention;"* ]]; then
    FAILED_STEP="运行 FlashAttention 拒绝契约测试"
    (cd ../plugin_test && python -m unittest test_flash_attention_rejection_contract)
fi

FAILED_STEP="运行 python api 测试"
echo "======================================================"
echo "run python api tests"
cd ../python_api_test
# Use the same native operators for Python and plugin tests. Standalone JIT
# examples (e.g. axpy) have no tecoops interface and are excluded.
IFS=';' read -ra candidates <<< "$ops"
if [[ "${AFFECT_OPS:-}" == all ]]; then
    candidates=(../teco/interface/ops/*.cpp)
elif [[ -z "$ops" && ! -e ../.git ]]; then
    # Archives lack a diff. Smoke-test only dedicated api/<op>.cpp bindings.
    candidates=(../api/*.cpp)
fi
plugin_ops=()
for candidate in "${candidates[@]}"; do
    op=${candidate##*/}
    op=${op%.cpp}
    [[ -f "../teco/interface/ops/${op}.cpp" ]] || continue
    if [[ -f "test_${op}.py" ]]; then
        echo "Running test for operator: ${op}"
        python "test_${op}.py"
        echo "test_${op}.py: $?"
    fi
    if [[ -f "../plugin_test/test_plugin_${op}.py" ]]; then
        plugin_ops+=("${op}")
    fi
done

FAILED_STEP="运行 plugin api 测试"
echo "======================================================"
echo "run plugin api tests"
if (( ${#plugin_ops[@]} )); then
    tvm_dir=$(set -o pipefail; python -c "import tvm, os; print(os.path.dirname(tvm.__file__))" | tail -n 1)
    export LD_LIBRARY_PATH="$(realpath ../api/tecoops):${tvm_dir}:${LD_LIBRARY_PATH}"
    cd ../plugin_test
    for op in "${plugin_ops[@]}"; do
        echo "Running plugin test for operator: ${op}"
        python "test_plugin_${op}.py"
        echo "test_plugin_${op}.py: $?"
    done
fi

echo "======================================================"
echo "测试成功"
exit 0
