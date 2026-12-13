# Copyright 2020 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""TensorFlow Lite Python Interface: Sanity check."""
import json
import os
import re

from tensorflow.lite.tools import test_utils
from tensorflow.lite.tools import visualize
from tensorflow.python.framework import test_util
from tensorflow.python.platform import test

_MALICIOUS_DESCRIPTION = 'INJ_DESC<img src=x onerror=alert(1)>'
_MALICIOUS_TENSOR_NAME = 'INJ_TENSOR<svg onload=alert(2)>'
_MALICIOUS_CUSTOM_OP_CODE = 'INJ_OP</script><script>alert(3)</script>'
_MALICIOUS_OPTION_STRING = 'INJ_OPT<img src=x onerror=alert(5)>'


def _BuildModelDictWithMaliciousStrings():
  """Builds a model dict with HTML/JS payloads in model-controlled fields."""
  return {
      'version': 3,
      'description': _MALICIOUS_DESCRIPTION,
      'operator_codes': [{
          'builtin_code': 32,  # BuiltinOperator.CUSTOM
          'custom_code': _MALICIOUS_CUSTOM_OP_CODE,
          'deprecated_builtin_code': 32,
          'version': 1,
      }],
      'subgraphs': [{
          'name': 'main',
          'tensors': [{
              'name': _MALICIOUS_TENSOR_NAME,
              'type': 0,  # FLOAT32
              'shape': [1, 2],
              'shape_signature': [1, 2],
              'buffer': 0,
              'is_variable': False,
              'quantization': {},
          }],
          'inputs': [0],
          'outputs': None,
          'operators': [{
              'opcode_index': 0,
              'inputs': None,
              'outputs': None,
              'builtin_options': {
                  'call_target_name': _MALICIOUS_OPTION_STRING
              },
              'builtin_options_type': 0,
          }],
      }],
      'buffers': [{'data': [1, 2, 3]}],
  }


class VisualizeTest(test_util.TensorFlowTestCase):

  def testTensorTypeToName(self):
    self.assertEqual('FLOAT32', visualize.TensorTypeToName(0))

  def testBuiltinCodeToName(self):
    self.assertEqual('HASHTABLE_LOOKUP', visualize.BuiltinCodeToName(10))

  def testEscapeHtml(self):
    self.assertIsNone(visualize._EscapeHtml(None))
    self.assertEqual('plain', visualize._EscapeHtml('plain'))
    self.assertEqual('&lt;img src=x&gt;',
                     visualize._EscapeHtml('<img src=x>'))
    # Non-string values are stringified before escaping.
    self.assertEqual('[1, 2]', visualize._EscapeHtml([1, 2]))

  def testEscapedModelString(self):
    self.assertEqual('&lt;svg onload=alert(2)&gt;',
                     visualize.EscapedModelString('<svg onload=alert(2)>'))
    # Names may also be stored as lists of byte values in flatbuffer dicts.
    self.assertEqual(
        '&lt;svg onload=alert(2)&gt;',
        visualize.EscapedModelString(
            [ord(c) for c in '<svg onload=alert(2)>']))
    self.assertEqual('', visualize.EscapedModelString(None))

  def testFlatbufferToDict(self):
    model = test_utils.build_mock_flatbuffer_model()
    model_dict = visualize.CreateDictFromFlatbuffer(model)
    self.assertEqual(test_utils.TFLITE_SCHEMA_VERSION, model_dict['version'])
    self.assertEqual(1, len(model_dict['subgraphs']))
    self.assertEqual(2, len(model_dict['operator_codes']))
    self.assertEqual(3, len(model_dict['buffers']))
    self.assertEqual(3, len(model_dict['subgraphs'][0]['tensors']))
    self.assertEqual(0, model_dict['subgraphs'][0]['tensors'][0]['buffer'])

  def testVisualize(self):
    model = test_utils.build_mock_flatbuffer_model()
    tmp_dir = self.get_temp_dir()
    model_filename = os.path.join(tmp_dir, 'model.tflite')
    with open(model_filename, 'wb') as model_file:
      model_file.write(model)

    html_text = visualize.create_html(model_filename)

    # It's hard to test debug output without doing a full HTML parse,
    # but at least sanity check that expected identifiers are present.
    self.assertRegex(
        html_text, re.compile(r'%s' % model_filename, re.MULTILINE | re.DOTALL))
    self.assertRegex(html_text,
                     re.compile(r'input_tensor', re.MULTILINE | re.DOTALL))
    self.assertRegex(html_text,
                     re.compile(r'constant_tensor', re.MULTILINE | re.DOTALL))
    self.assertRegex(html_text, re.compile(r'ADD', re.MULTILINE | re.DOTALL))

  def testVisualizeEscapesModelControlledStrings(self):
    """Model-controlled strings must be escaped in the generated HTML.

    Descriptions, tensor names, custom operator codes and builtin option
    strings all come from the inspected model, so they must never be
    interpolated into the HTML output unescaped: doing so lets a malicious
    model execute script in the browser when the visualization is viewed.
    """
    model = _BuildModelDictWithMaliciousStrings()
    tmp_dir = self.get_temp_dir()
    model_filename = os.path.join(tmp_dir, 'model.json')
    with open(model_filename, 'w') as model_file:
      json.dump(model, model_file)

    html_text = visualize.create_html(model_filename)

    # No raw markup from the model may reach the generated page.
    self.assertNotIn('<img src=x onerror=', html_text)
    self.assertNotIn('<svg onload=', html_text)
    self.assertNotIn('</script><script>alert(3)</script>', html_text)
    self.assertNotIn('<script>alert(', html_text)
    # The tensor table, the hover tooltips and the d3 graph data (embedded in
    # a <script> block) all render the malicious names.
    self.assertIn('&lt;img src=x onerror=alert(1)&gt;', html_text)
    self.assertIn('&lt;svg onload=alert(2)&gt;', html_text)
    self.assertIn('&lt;/script&gt;&lt;script&gt;alert(3)&lt;/script&gt; (0)',
                  html_text)
    self.assertIn('&lt;img src=x onerror=alert(5)&gt;', html_text)


if __name__ == '__main__':
  test.main()
